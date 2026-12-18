from __future__ import print_function, division

import csv
import functools
import json
import os
import random
import warnings

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.dataloader import default_collate
from torch.utils.data.sampler import SubsetRandomSampler


def get_train_val_test_loader(dataset, collate_fn=default_collate,
                              batch_size=64, train_ratio=None,
                              val_ratio=0.1, test_ratio=0.1, return_test=False,
                              num_workers=1, pin_memory=False, **kwargs):
    """
    Utility function for dividing a dataset to train, val, test datasets.

    Patch (2) from SI Table S4b note a: handles explicit `test_size == 0`
    (`indices[train_size:train_size+valid_size]`) so held-out test entries
    can be strictly excluded during development training and checkpoint selection.
    """
    total_size = len(dataset)
    if kwargs.get('train_size') is None:
        if train_ratio is None:
            assert val_ratio + test_ratio < 1
            train_ratio = 1 - val_ratio - test_ratio
            print(f'[Warning] train_ratio is None, using 1 - val_ratio - '
                  f'test_ratio = {train_ratio} as training data.')
        else:
            assert train_ratio + val_ratio + test_ratio <= 1
    indices = list(range(total_size))
    if kwargs.get('train_size') is not None:
        train_size = kwargs['train_size']
    else:
        train_size = int(train_ratio * total_size)
    if kwargs.get('test_size') is not None:
        test_size = kwargs['test_size']
    else:
        test_size = int(test_ratio * total_size)
    if kwargs.get('val_size') is not None:
        valid_size = kwargs['val_size']
    else:
        valid_size = int(val_ratio * total_size)
    train_sampler = SubsetRandomSampler(indices[:train_size])
    if test_size == 0:
        val_sampler = SubsetRandomSampler(
            indices[train_size:train_size + valid_size])
    else:
        val_sampler = SubsetRandomSampler(
            indices[-(valid_size + test_size):-test_size])
    if return_test:
        if test_size == 0:
            test_sampler = SubsetRandomSampler([])
        else:
            test_sampler = SubsetRandomSampler(indices[-test_size:])
    train_loader = DataLoader(dataset, batch_size=batch_size,
                              sampler=train_sampler,
                              num_workers=num_workers,
                              collate_fn=collate_fn, pin_memory=pin_memory)
    val_loader = DataLoader(dataset, batch_size=batch_size,
                            sampler=val_sampler,
                            num_workers=num_workers,
                            collate_fn=collate_fn, pin_memory=pin_memory)
    if return_test:
        test_loader = DataLoader(dataset, batch_size=batch_size,
                                 sampler=test_sampler,
                                 num_workers=num_workers,
                                 collate_fn=collate_fn, pin_memory=pin_memory)
        return train_loader, val_loader, test_loader
    else:
        return train_loader, val_loader


def collate_pool(dataset_list):
    """Collate a list of crystal graph items into a mini-batch."""
    batch_atom_fea, batch_nbr_fea, batch_nbr_fea_idx = [], [], []
    crystal_atom_idx, batch_target = [], []
    batch_cif_ids = []
    base_idx = 0
    for i, ((atom_fea, nbr_fea, nbr_fea_idx), target, cif_id)\
            in enumerate(dataset_list):
        n_i = atom_fea.shape[0]
        batch_atom_fea.append(atom_fea)
        batch_nbr_fea.append(nbr_fea)
        batch_nbr_fea_idx.append(nbr_fea_idx + base_idx)
        new_idx = torch.LongTensor(np.arange(n_i) + base_idx)
        crystal_atom_idx.append(new_idx)
        batch_target.append(target)
        batch_cif_ids.append(cif_id)
        base_idx += n_i
    return (torch.cat(batch_atom_fea, dim=0),
            torch.cat(batch_nbr_fea, dim=0),
            torch.cat(batch_nbr_fea_idx, dim=0),
            crystal_atom_idx),\
        torch.stack(batch_target, dim=0),\
        batch_cif_ids


class GaussianDistance(object):
    """
    Expands interatomic distance by a 41-dimensional Gaussian radial basis.

    Patch (1) from SI Table S4b note a: explicit float64/float32-clean grid construction
    compatible with PyTorch 2.x tensor conversions.
    """
    def __init__(self, dmin, dmax, step, var=None):
        assert dmin < dmax
        assert dmax - dmin > step
        self.filter = np.arange(float(dmin), float(dmax) + float(step), float(step), dtype=np.float64)
        if var is None:
            var = float(step)
        self.var = float(var)

    def expand(self, distances):
        return np.exp(-(distances[..., np.newaxis] - self.filter)**2 /
                      self.var**2)


class AtomInitializer(object):
    """Base class for initializing element-level atom feature vectors."""
    def __init__(self, atom_types):
        self.atom_types = set(atom_types)
        self._embedding = {}

    def get_atom_fea(self, atom_type):
        assert atom_type in self.atom_types
        return self._embedding[atom_type]

    def load_state_dict(self, state_dict):
        self._embedding = state_dict
        self.atom_types = set(self._embedding.keys())
        self._decodedict = {idx: atom_type for atom_type, idx in
                            self._embedding.items()}

    def state_dict(self):
        return self._embedding

    def decode(self, idx):
        if not hasattr(self, '_decodedict'):
            self._decodedict = {idx: atom_type for atom_type, idx in
                                self._embedding.items()}
        return self._decodedict[idx]


class AtomCustomJSONInitializer(AtomInitializer):
    """Initialize atom feature vectors from a JSON dictionary (`{"1": [...], ...}`)."""
    def __init__(self, elem_embedding_file):
        with open(elem_embedding_file, encoding='utf-8') as f:
            elem_embedding = json.load(f)
        elem_embedding = {int(key): value for key, value
                          in elem_embedding.items()}
        atom_types = set(elem_embedding.keys())
        super(AtomCustomJSONInitializer, self).__init__(atom_types)
        for key, value in elem_embedding.items():
            self._embedding[key] = np.array(value, dtype=float)


class CIFData(Dataset):
    """
    Crystal graph dataset reading either raw CIF files or an offline `.npz` neighbor cache.

    Implements Patches (2), (3), and (4) from SI Table S4b note a:
    - `shuffle=False` support for deterministic split index slices;
    - deterministic neighbor tie-breaking at `1e-6` Angstrom tolerance (`round(float(d), 6), int(idx)`);
    - `--nbr-cache` `.npz` precomputed crystal graph loading identical to CIF parsing.
    """
    def __init__(self, root_dir, max_num_nbr=12, radius=8, dmin=0, step=0.2,
                 random_seed=123, shuffle=True, nbr_cache=None):
        self.root_dir = root_dir
        self.max_num_nbr, self.radius = max_num_nbr, radius
        assert os.path.exists(root_dir), 'root_dir does not exist!'
        id_prop_file = os.path.join(self.root_dir, 'id_prop.csv')
        assert os.path.exists(id_prop_file), 'id_prop.csv does not exist!'
        with open(id_prop_file, encoding='utf-8-sig', newline='') as f:
            reader = csv.reader(f)
            self.id_prop_data = [row for row in reader if row]
        if shuffle:
            random.seed(random_seed)
            random.shuffle(self.id_prop_data)
        atom_init_file = os.path.join(self.root_dir, 'atom_init.json')
        assert os.path.exists(atom_init_file), 'atom_init.json does not exist!'
        self.ari = AtomCustomJSONInitializer(atom_init_file)
        self.gdf = GaussianDistance(dmin=dmin, dmax=self.radius, step=step)
        self.nbr_cache = nbr_cache
        if nbr_cache is not None:
            with np.load(nbr_cache, allow_pickle=False) as cached:
                assert float(cached['radius']) == float(self.radius), (
                    f"nbr_cache radius {float(cached['radius'])} != {self.radius}")
                assert int(cached['max_num_nbr']) == int(self.max_num_nbr), (
                    f"nbr_cache max_num_nbr {int(cached['max_num_nbr'])} != {self.max_num_nbr}")
                self._cache_z = cached['z_uint8']
                self._cache_dist = cached['nbr_dist_f64']
                self._cache_idx = cached['nbr_idx_i64']
                self._cache_offsets = cached['offsets']
                cache_ids = cached['qmof_ids']
            self._cache_pos = {str(qid): idx for idx, qid in enumerate(cache_ids)}

    def __len__(self):
        return len(self.id_prop_data)

    def __getitem__(self, idx):
        if self.nbr_cache is not None:
            return self._getitem_from_nbr_cache(idx)
        return self._getitem_from_cif(idx)

    def _getitem_from_nbr_cache(self, idx):
        cif_id, target = self.id_prop_data[idx]
        pos = self._cache_pos[cif_id]
        s0 = int(self._cache_offsets[pos])
        s1 = int(self._cache_offsets[pos + 1])
        z_arr = self._cache_z[s0:s1]
        nbr_fea = self._cache_dist[s0:s1]
        nbr_fea_idx = self._cache_idx[s0:s1]
        atom_fea = np.vstack([self.ari.get_atom_fea(int(z))
                              for z in z_arr])
        nbr_fea = self.gdf.expand(nbr_fea)
        atom_fea = torch.tensor(atom_fea, dtype=torch.float32)
        nbr_fea = torch.tensor(nbr_fea, dtype=torch.float32)
        nbr_fea_idx = torch.tensor(nbr_fea_idx, dtype=torch.long)
        target = torch.tensor([float(target)], dtype=torch.float32)
        return (atom_fea, nbr_fea, nbr_fea_idx), target, cif_id

    @functools.lru_cache(maxsize=None)
    def _getitem_from_cif(self, idx):
        from pymatgen.core.structure import Structure

        cif_id, target = self.id_prop_data[idx]
        crystal = Structure.from_file(os.path.join(self.root_dir,
                                                   cif_id + '.cif'))
        atom_fea = np.vstack([self.ari.get_atom_fea(crystal[i].specie.number)
                              for i in range(len(crystal))])
        all_nbrs = crystal.get_all_neighbors(self.radius, include_index=True)
        # Patch (3): deterministic tie-breaking at 1e-6 Angstrom distance tolerance
        all_nbrs = [
            sorted(nbrs, key=lambda x: (round(float(x[1]), 6), int(x[2])))
            for nbrs in all_nbrs
        ]
        nbr_fea_idx, nbr_fea = [], []
        for nbr in all_nbrs:
            if len(nbr) < self.max_num_nbr:
                warnings.warn('{} not find enough neighbors to build graph. '
                              'If it happens frequently, consider increase '
                              'radius.'.format(cif_id))
                nbr_fea_idx.append(list(map(lambda x: int(x[2]), nbr)) +
                                   [0] * (self.max_num_nbr - len(nbr)))
                nbr_fea.append(list(map(lambda x: float(x[1]), nbr)) +
                               [self.radius + 1.] * (self.max_num_nbr -
                                                     len(nbr)))
            else:
                nbr_fea_idx.append(list(map(lambda x: int(x[2]),
                                            nbr[:self.max_num_nbr])))
                nbr_fea.append(list(map(lambda x: float(x[1]),
                                        nbr[:self.max_num_nbr])))
        nbr_fea_idx, nbr_fea = np.array(nbr_fea_idx), np.array(nbr_fea, dtype=np.float64)
        nbr_fea = self.gdf.expand(nbr_fea)
        atom_fea = torch.tensor(atom_fea, dtype=torch.float32)
        nbr_fea = torch.tensor(nbr_fea, dtype=torch.float32)
        nbr_fea_idx = torch.tensor(nbr_fea_idx, dtype=torch.long)
        target = torch.tensor([float(target)], dtype=torch.float32)
        return (atom_fea, nbr_fea, nbr_fea_idx), target, cif_id
