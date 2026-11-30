from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from unittest.mock import MagicMock

import numpy as np

from CodeEntropy.levels.dihedrals.dihedral_finder import DihedralDefinitions


@dataclass
class FakeAtom:
    """Small test double for an MDAnalysis Atom."""

    index: int
    bonded_atoms: Any = None
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)


class FakeUniverseAtoms:
    """Indexable fake universe atom container."""

    def __init__(self, universe: FakeUniverse) -> None:
        self._universe = universe

    def __getitem__(self, indices: int | list[int] | tuple[int, ...]) -> Any:
        if isinstance(indices, int):
            return self._universe.atom_by_index[int(indices)]

        return FakeAtomGroup(
            [self._universe.atom_by_index[int(index)] for index in indices],
            universe=self._universe,
        )


class FakeUniverse:
    """Small fake universe supporting ``universe.atoms[indices]``."""

    def __init__(self, atoms: list[FakeAtom]) -> None:
        self.indices = {int(atom.index) for atom in atoms}
        self.atom_by_index = {int(atom.index): atom for atom in atoms}
        self.atoms = FakeUniverseAtoms(self)


class FakeAtomGroup:
    """Small AtomGroup-like test double for topology discovery tests."""

    def __init__(
        self,
        atoms: list[FakeAtom],
        *,
        residues: list[Any] | None = None,
        dihedrals: list[Any] | None = None,
        select_map: dict[str, Any] | None = None,
        universe: FakeUniverse | None = None,
    ) -> None:
        self._atoms = list(atoms)
        self.residues = FakeResidueGroup(residues or [])
        self.dihedrals = list(dihedrals or [])
        self._select_map = dict(select_map or {})
        self.universe = universe

    @property
    def atoms(self) -> FakeAtomGroup:
        return self

    @property
    def indices(self) -> list[int]:
        return [int(atom.index) for atom in self._atoms]

    def __iter__(self):
        return iter(self._atoms)

    def __getitem__(self, index: int) -> FakeAtomGroup:
        return FakeAtomGroup([self._atoms[index]], universe=self.universe)

    @property
    def positions(self) -> np.ndarray:
        return np.array([atom.position for atom in self._atoms], dtype=float)

    def center_of_geometry(self) -> tuple[float, float, float]:
        n_atoms = len(self._atoms)
        return tuple(
            sum(atom.position[axis] for atom in self._atoms) / n_atoms
            for axis in range(3)
        )

    def __len__(self) -> int:
        return len(self._atoms)

    def __add__(self, other: FakeAtomGroup) -> FakeAtomGroup:
        dihedrals = list(self.dihedrals)
        dihedrals += [
            dihedral
            for dihedral in other.dihedrals
            if not any(dihedral is existing for existing in dihedrals)
        ]
        return FakeAtomGroup(
            self._atoms + other._atoms,
            dihedrals=dihedrals,
            universe=self.universe or other.universe,
        )

    def select_atoms(self, select_string: str, updating: bool = False) -> Any:
        if select_string.startswith("resindex"):
            return self._select_map[select_string]
        elif select_string not in self._select_map:
            raise AssertionError(f"Unexpected selection: {select_string!r}")
        return self._select_map[select_string]


@dataclass
class FakeResidue:
    """Small residue test double."""

    atoms: FakeAtomGroup
    resindex: int = 0


class FakeResidueGroup(list):
    """List of residues exposing ``resindices`` like an MDAnalysis ResidueGroup."""

    @property
    def resindices(self) -> list[int]:
        return [int(residue.resindex) for residue in self]


@dataclass
class FakeDihedral:
    """Small dihedral topology object."""

    atoms: FakeAtomGroup


def test_method_res_bonds_ua():
    dd = DihedralDefinitions()
    atoms = [FakeAtom(index) for index in range(4)]
    universe = FakeUniverse(atoms)
    atom_group = FakeAtomGroup(atoms, universe=universe)
    dihedral = FakeDihedral(atom_group)

    data_container = FakeAtomGroup(
        atoms,
        dihedrals=[dihedral],
        universe=universe,
    )

    result = dd.method_res_bonds(data_container, "united_atom")

    assert len(result) == 1
    assert result[0] is atom_group
    assert result[0].indices == [0, 1, 2, 3]


def test_method_res_bonds_res():
    dd = DihedralDefinitions()
    atoms = [FakeAtom(index) for index in range(4)]
    universe = FakeUniverse(atoms)

    # Create bonds between consecutive residues.
    atoms[0].bonded_atoms = FakeAtomGroup([atoms[1]], universe=universe)
    atoms[1].bonded_atoms = FakeAtomGroup([atoms[0]], universe=universe)
    atoms[2].bonded_atoms = FakeAtomGroup([atoms[3]], universe=universe)
    atoms[3].bonded_atoms = FakeAtomGroup([atoms[2]], universe=universe)

    residues = [FakeResidue(FakeAtomGroup([atom], universe=universe)) for atom in atoms]

    data_container = MagicMock()
    data_container.residues = residues

    result = dd.method_res_bonds(data_container, "residue")

    assert len(result) == 1
    assert result[0].indices == [0, 1, 2, 3]


def test_method_res_points_ua():
    dd = DihedralDefinitions()
    atoms = [FakeAtom(index) for index in range(4)]
    universe = FakeUniverse(atoms)
    atom_group = FakeAtomGroup(atoms, universe=universe)
    dihedral = FakeDihedral(atom_group)

    data_container = FakeAtomGroup(
        atoms,
        dihedrals=[dihedral],
        universe=universe,
    )

    result = dd.method_res_points(data_container, "united_atom")

    assert len(result) == 1
    assert result[0] is atom_group
    assert result[0].indices == [0, 1, 2, 3]


def test_method_res_points_res():
    dd = DihedralDefinitions()
    atoms = [FakeAtom(index) for index in range(4)]
    universe = FakeUniverse(atoms)

    residues = [
        FakeResidue(FakeAtomGroup([atom], universe=universe), resindex=atom.index)
        for atom in atoms
    ]

    # Each single-atom residue has exactly one edge atom, so that atom is used
    # as the residue's point.
    select_map = {
        f"resindex {atom.index} and bonded not resindex {atom.index}": FakeAtomGroup(
            [atom], universe=universe
        )
        for atom in atoms
    }

    data_container = FakeAtomGroup(
        atoms,
        residues=residues,
        select_map=select_map,
        universe=universe,
    )

    result = dd.method_res_points(data_container, "residue")

    assert len(result) == 1
    assert result[0].indices == [0, 1, 2, 3]


def test_method_res_points_res_uses_global_resindex_for_point_search():
    dd = DihedralDefinitions()
    atoms = [FakeAtom(index, position=(float(index), 0.0, 0.0)) for index in range(8)]
    universe = FakeUniverse(atoms)

    # Four two-atom residues whose global resindices do not start at zero, as
    # for any molecule after the first in a multi-molecule system.
    resindices = [10, 11, 12, 13]
    residues = [
        FakeResidue(
            FakeAtomGroup(atoms[2 * i : 2 * i + 2], universe=universe),
            resindex=resindex,
        )
        for i, resindex in enumerate(resindices)
    ]

    select_map = {}
    for i, resindex in enumerate(resindices):
        first, second = atoms[2 * i], atoms[2 * i + 1]
        # Two edge atoms, so the point is searched near their centre.
        select_map[f"resindex {resindex} and bonded not resindex {resindex}"] = (
            FakeAtomGroup([first, second], universe=universe)
        )
        select_map[f"point {2 * i + 0.5} 0.0 0.0 1.3 and resindex {resindex}"] = (
            FakeAtomGroup([second], universe=universe)
        )

    data_container = FakeAtomGroup(
        atoms,
        residues=residues,
        select_map=select_map,
        universe=universe,
    )

    result = dd.method_res_points(data_container, "residue")

    assert len(result) == 1
    assert result[0].indices == [1, 3, 5, 7]


def test_method_res_pairs_ua():
    dd = DihedralDefinitions()
    atoms = [FakeAtom(index) for index in range(4)]
    universe = FakeUniverse(atoms)
    atom_group = FakeAtomGroup(atoms, universe=universe)
    dihedral = FakeDihedral(atom_group)

    data_container = FakeAtomGroup(
        atoms,
        dihedrals=[dihedral],
        universe=universe,
    )

    result = dd.method_res_pairs(data_container, "united_atom")

    assert len(result) == 1
    assert result[0] is atom_group
    assert result[0].indices == [0, 1, 2, 3]


def test_method_res_pairs_res():
    dd = DihedralDefinitions()
    atoms = [FakeAtom(index, position=(float(index), 0.0, 0.0)) for index in range(4)]
    universe = FakeUniverse(atoms)

    # Two residues of two atoms each, joined by a bond between atoms 1 and 2.
    atoms[0].bonded_atoms = FakeAtomGroup([atoms[1]], universe=universe)
    atoms[1].bonded_atoms = FakeAtomGroup([atoms[0], atoms[2]], universe=universe)
    atoms[2].bonded_atoms = FakeAtomGroup([atoms[1], atoms[3]], universe=universe)
    atoms[3].bonded_atoms = FakeAtomGroup([atoms[2]], universe=universe)

    residues = [
        FakeResidue(FakeAtomGroup(atoms[0:2], universe=universe), resindex=0),
        FakeResidue(FakeAtomGroup(atoms[2:4], universe=universe), resindex=1),
    ]

    # Atoms nearest each residue's centre of geometry.
    select_map = {
        "point 0.5 0.0 0.0 1.5 and resindex 0": FakeAtomGroup(
            [atoms[0]], universe=universe
        ),
        "point 2.5 0.0 0.0 1.5 and resindex 1": FakeAtomGroup(
            [atoms[3]], universe=universe
        ),
    }

    data_container = FakeAtomGroup(
        atoms,
        residues=residues,
        select_map=select_map,
        universe=universe,
    )

    result = dd.method_res_pairs(data_container, "residue")

    assert len(result) == 1
    assert result[0].indices == [0, 1, 2, 3]


def test_method_res_pairs_res_falls_back_to_nearest_atom_to_center():
    dd = DihedralDefinitions()
    x_positions = [0.0, 1.0, 5.0, 6.0, 10.0, 11.0]
    atoms = [
        FakeAtom(index, position=(x, 0.0, 0.0)) for index, x in enumerate(x_positions)
    ]
    universe = FakeUniverse(atoms)

    # Residues joined by a bond between atoms 2 and 3.
    atoms[2].bonded_atoms = FakeAtomGroup([atoms[3]], universe=universe)
    atoms[3].bonded_atoms = FakeAtomGroup([atoms[2]], universe=universe)

    residues = [
        FakeResidue(FakeAtomGroup(atoms[0:3], universe=universe), resindex=0),
        FakeResidue(FakeAtomGroup(atoms[3:6], universe=universe), resindex=1),
    ]

    # No atom lies within 1.5 A of either centre (x = 2.0 and x = 9.0), so
    # the atoms nearest each centre (atoms 1 and 4) are used instead.
    select_map = {
        "point 2.0 0.0 0.0 1.5 and resindex 0": FakeAtomGroup([], universe=universe),
        "point 9.0 0.0 0.0 1.5 and resindex 1": FakeAtomGroup([], universe=universe),
    }

    data_container = FakeAtomGroup(
        atoms,
        residues=residues,
        select_map=select_map,
        universe=universe,
    )

    result = dd.method_res_pairs(data_container, "residue")

    assert len(result) == 1
    assert result[0].indices == [1, 2, 3, 4]


def test_method_res_pairs_res_skips_pairs_with_multiple_bonds():
    dd = DihedralDefinitions()
    atoms = [FakeAtom(index, position=(float(index), 0.0, 0.0)) for index in range(4)]
    universe = FakeUniverse(atoms)

    # Two bonds between the residues (0-2 and 1-3) give more than four atoms.
    atoms[0].bonded_atoms = FakeAtomGroup([atoms[2]], universe=universe)
    atoms[1].bonded_atoms = FakeAtomGroup([atoms[3]], universe=universe)
    atoms[2].bonded_atoms = FakeAtomGroup([atoms[0]], universe=universe)
    atoms[3].bonded_atoms = FakeAtomGroup([atoms[1]], universe=universe)

    residues = [
        FakeResidue(FakeAtomGroup(atoms[0:2], universe=universe), resindex=0),
        FakeResidue(FakeAtomGroup(atoms[2:4], universe=universe), resindex=1),
    ]

    select_map = {
        "point 0.5 0.0 0.0 1.5 and resindex 0": FakeAtomGroup(
            [atoms[0]], universe=universe
        ),
        "point 2.5 0.0 0.0 1.5 and resindex 1": FakeAtomGroup(
            [atoms[3]], universe=universe
        ),
    }

    data_container = FakeAtomGroup(
        atoms,
        residues=residues,
        select_map=select_map,
        universe=universe,
    )

    result = dd.method_res_pairs(data_container, "residue")

    assert result == []


def test_method_ua_backbone_ua():
    dd = DihedralDefinitions()
    atoms = [FakeAtom(index) for index in range(4)]
    universe = FakeUniverse(atoms)
    atom_group = FakeAtomGroup(atoms, universe=universe)
    dihedral = FakeDihedral(atom_group)

    data_container = FakeAtomGroup(
        atoms,
        dihedrals=[dihedral],
        universe=universe,
    )

    result = dd.method_ua_backbone(data_container, "united_atom")

    assert len(result) == 1
    assert result[0] is atom_group
    assert result[0].indices == [0, 1, 2, 3]


def test_method_ua_backbone_res():
    dd = DihedralDefinitions()
    atoms = [FakeAtom(index) for index in range(4)]
    universe = FakeUniverse(atoms)
    atom_group = FakeAtomGroup(atoms, universe=universe)
    dihedral = FakeDihedral(atom_group)

    residues = [
        FakeResidue(FakeAtomGroup([atom], universe=universe), resindex=atom.index)
        for atom in atoms
    ]

    # Backbone selection starts empty; each residue contributes its single
    # edge atom, which takes part in the backbone dihedral.
    select_map = {"name H and not name H": FakeAtomGroup([], universe=universe)}
    select_map.update(
        {
            f"resindex {atom.index} and bonded not resindex {atom.index}": (
                FakeAtomGroup([atom], dihedrals=[dihedral], universe=universe)
            )
            for atom in atoms
        }
    )

    data_container = FakeAtomGroup(
        atoms,
        residues=residues,
        select_map=select_map,
        universe=universe,
    )

    result = dd.method_ua_backbone(data_container, "residue")

    assert len(result) == 1
    assert result[0].indices == [0, 1, 2, 3]


def test_method_ua_backbone_res_uses_chain_and_excludes_off_backbone_dihedrals():
    dd = DihedralDefinitions()
    atoms = [FakeAtom(index) for index in range(6)]
    universe = FakeUniverse(atoms)

    def group(indices: list[int], **kwargs: Any) -> FakeAtomGroup:
        return FakeAtomGroup([atoms[i] for i in indices], universe=universe, **kwargs)

    # Atoms 0-4 form the backbone; atom 5 is a side-chain atom on residue 1.
    backbone_dihedrals = [
        FakeDihedral(group([0, 1, 2, 3])),
        FakeDihedral(group([1, 2, 3, 4])),
    ]
    side_chain_dihedral = FakeDihedral(group([5, 2, 3, 4]))
    all_dihedrals = backbone_dihedrals + [side_chain_dihedral]

    def touching(indices: list[int]) -> list[FakeDihedral]:
        """Dihedrals involving any of the atoms, as ``AtomGroup.dihedrals``."""
        return [d for d in all_dihedrals if set(d.atoms.indices) & set(indices)]

    residues = [
        FakeResidue(group([0]), resindex=0),
        FakeResidue(group([1, 2, 3, 5]), resindex=1),
        FakeResidue(group([4]), resindex=2),
    ]

    # Residue 1 has two edge atoms, so the backbone chain between them is used.
    chain = [group([i], dihedrals=touching([i])) for i in (1, 2, 3)]
    dd._axes = MagicMock()
    dd._axes.get_chain.return_value = chain

    select_map = {
        "name H and not name H": group([]),
        "resindex 0 and bonded not resindex 0": group([0], dihedrals=touching([0])),
        "resindex 1 and bonded not resindex 1": group([1, 3]),
        "resindex 2 and bonded not resindex 2": group([4], dihedrals=touching([4])),
    }

    data_container = group(
        list(range(6)),
        residues=residues,
        select_map=select_map,
    )

    result = dd.method_ua_backbone(data_container, "residue")

    dd._axes.get_chain.assert_called_once()
    assert dd._axes.get_chain.call_args.args[0] is residues[1]
    assert [d.indices for d in result] == [[0, 1, 2, 3], [1, 2, 3, 4]]
