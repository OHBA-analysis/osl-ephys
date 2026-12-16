"""The activity of the eyes, reconstructed from the MEG with an LCMV beamformer.

Each eye is an electrical dipole along the line of sight (the cornea is
positive relative to the retina), which rotates with the eye and changes when
the eyelid closes. It is modeled as a dipole at the center of each eye with
two orientations: left-right (horizontal gaze) and up-down (vertical gaze and
blinks). MEG cannot see the third orientation, which is close to radial.

The eyes are outside the inner skull, so they are not in the forward model of
the brain: their lead fields are computed here, with a sphere fitted to the
scalp or a single-shell BEM of the scalp. The beamformer uses the data
covariance and whitening of the session's LCMV filters, with joint unit-gain
weights for the four dipoles so that the two eyes, which move together, do not
cancel each other.
"""

from __future__ import annotations

import numpy as np
import nibabel as nib
import mne
from mne.io.constants import FIFF
from mne.transforms import apply_trans, invert_transform
from mne.utils import _reg_pinv
from osl_ephys.session import Session, check_up_to_date
from osl_ephys.rhino import forward as rhino_forward
from osl_ephys.source_recon.beamforming import lcmv

# Centers of the eyeballs in the MNI152 template (mm)
EYE_CENTERS_MNI = np.array([[-34.0, 55.0, -37.0], [34.0, 55.0, -37.0]])

EYE_CHANNELS = [
    "eye_left_horizontal",
    "eye_left_vertical",
    "eye_right_horizontal",
    "eye_right_vertical",
]

# Defacing sets the voxels it removes to zero. An MRI with more zero voxels
# than this within _EYE_RADIUS of either eye center had its eyes cut.
_EYE_RADIUS = 14.0
_MAX_ZERO_FRACTION = 0.005


def eye_time_courses(
    session: Session,
    raw: mne.io.Raw | mne.Epochs | None = None,
    reject_by_annotation: str | None = "omit",
    reg: float = 2.0,
    head_model: str = "sphere",
) -> np.ndarray:
    """Horizontal and vertical activity of each eye, reconstructed from the MEG.

    Uses the data covariance and whitening of the session's LCMV filters
    (see :func:`lcmv_beamformer`), which must be for MEG channels only.

    Parameters
    ----------
    session : Session
        Files of the session.
    raw : mne.io.Raw or mne.Epochs, optional
        The data to reconstruct the eyes from. If None, session.preproc_file
        is used.
    reject_by_annotation : str | None
        How to treat the samples of a Raw object in annotations starting with
        'bad': 'omit' drops them, None keeps them.
    reg : float, optional
        Regularization of the data covariance, as in
        mne.beamformer.make_lcmv. The eyes are strong sources, so their
        weights need more regularization than the brain's to be robust to
        errors in the lead fields (e.g. from the head model or the position
        of the eyes).
    head_model : str, optional
        'sphere' (default) fits a sphere to the scalp surface, which works for
        any MRI, including a defaced one. 'bem' uses a single-shell BEM of the
        scalp surface, which needs an MRI that includes the eyes (see
        :func:`mri_includes_eyes`).

    Returns
    -------
    eye_data : np.ndarray
        Shape is (4, time) or (4, time, epochs), in the order of EYE_CHANNELS.
        Positive values are dipoles pointing right (horizontal) or up
        (vertical).

    Notes
    -----
    The eye time courses show what is left of the eyes in the data: little if
    ICA removed the ocular components.

    Read gaze from the mean of both eyes. At a blink both eyes rotate up
    and towards the nose, so the vertical channels rise together while the
    horizontal channels move in opposite directions and cancel in the mean.
    """
    check_up_to_date(session, "LCMV filters")
    data, filters, epochs_shape = lcmv._get_filter_input_data(
        session, raw, reject_by_annotation
    )

    # Whitened lead fields and data covariance (the whitener includes the
    # SSP projectors, as it does for the data)
    whitener = filters["whitener"]
    L = whitener @ _eye_leadfields(session, filters["ch_names"], head_model)
    data_cov = mne.pick_channels_cov(
        filters["data_cov"], include=filters["ch_names"], ordered=True
    )
    C = whitener @ data_cov._get_square() @ whitener.T
    C_inv, _, _ = _reg_pinv(C, reg, filters["rank"])

    # Joint unit-gain weights, (L^T C^-1 L)^-1 L^T C^-1, normalized to unit
    # noise gain
    W = np.linalg.pinv(L.T @ C_inv @ L) @ L.T @ C_inv
    W /= np.linalg.norm(W, axis=1, keepdims=True)

    eye_data = W @ data
    eye_data -= eye_data.mean(axis=1, keepdims=True)
    if epochs_shape is not None:
        eye_data = eye_data.reshape(len(W), *epochs_shape)
    return eye_data


def mri_includes_eyes(session: Session) -> bool:
    """Whether the session's MRI includes the eyes, so the BEM can be used.

    Defacing sets the voxels it removes to zero, so an MRI whose voxels near
    an eye center are zero (or that does not cover the eyes) had its eyes
    removed. A defacing tool that replaces or blurs the face is not detected.

    Parameters
    ----------
    session : Session
        Files of the session.

    Returns
    -------
    includes_eyes : bool
        Whether no more than 0.5% of the voxels within 14 mm of each eye
        center are zero.
    """
    img = nib.load(session.surfaces.mri_file)
    mri = np.asanyarray(img.dataobj)
    affine = img.header.get_sform()
    voxel_size = np.abs(np.linalg.det(affine[:3, :3])) ** (1 / 3)
    centers = rhino_forward._mni_to_mri(session.surfaces, EYE_CENTERS_MNI)

    for side, center in zip(["left", "right"], centers):
        # Voxels within _EYE_RADIUS of the eye center
        ijk = np.round(nib.affines.apply_affine(np.linalg.inv(affine), center))
        n = int(np.ceil(_EYE_RADIUS / voxel_size)) + 1
        lo, hi = ijk.astype(int) - n, ijk.astype(int) + n + 1
        if np.any(lo < 0) or np.any(hi > mri.shape[:3]):
            print(f"The MRI does not cover the {side} eye.")
            return False
        block = np.stack(
            np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi)], indexing="ij"),
            axis=-1,
        )
        dist = np.linalg.norm(nib.affines.apply_affine(affine, block) - center, axis=-1)
        values = mri[tuple(block[dist <= _EYE_RADIUS].T)]
        zero_fraction = np.mean(values == 0)
        if zero_fraction > _MAX_ZERO_FRACTION:
            print(
                f"{zero_fraction:.1%} of the voxels near the {side} eye are zero: "
                "the MRI looks defaced."
            )
            return False
    return True


def _eye_leadfields(
    session: Session, ch_names: list[str], head_model: str
) -> np.ndarray:
    """Lead fields of the horizontal and vertical dipole of each eye.

    Parameters
    ----------
    session : Session
        Files of the session.
    ch_names : list of str
        Channels, in the order of the rows of the lead fields.
    head_model : str
        'sphere' or 'bem', see :func:`eye_time_courses`.

    Returns
    -------
    L : np.ndarray
        (n_channels, 4) lead fields, in the order of EYE_CHANNELS.
    """
    info, head_mri_t = rhino_forward._read_head_model(session)
    mri_head_t = invert_transform(head_mri_t)

    # The eye centers and the points 1 mm right of and 1 mm above them, in
    # scaled MRI coordinates (m)
    points = np.concatenate(
        [EYE_CENTERS_MNI, EYE_CENTERS_MNI + [1, 0, 0], EYE_CENTERS_MNI + [0, 0, 1]]
    )
    points = rhino_forward._mni_to_scaledmri(session, points) / 1000
    centers = points[:2]

    # Horizontal and vertical unit vectors at each eye, in head coordinates
    centers_head = apply_trans(mri_head_t, centers)
    right = apply_trans(mri_head_t, points[2:4]) - centers_head
    up = apply_trans(mri_head_t, points[4:6]) - centers_head
    orientations = np.stack([right, up], axis=1)  # (eyes, 2, xyz)
    orientations /= np.linalg.norm(orientations, axis=-1, keepdims=True)

    if head_model == "sphere":
        rr, _ = mne.read_surface(session.coreg.bet_outskin_surf_file)
        _, r0 = mne.bem._fit_sphere(apply_trans(mri_head_t, rr / 1000))
        bem = mne.make_sphere_model(r0, None, info, verbose=False)
    elif head_model == "bem":
        if not mri_includes_eyes(session):
            raise ValueError(
                "head_model='bem' needs an MRI that includes the eyes. "
                "Use head_model='sphere'."
            )
        bem = _scalp_bem(session)
    else:
        raise ValueError("head_model must be 'sphere' or 'bem'.")

    src = mne.setup_volume_source_space(
        pos=dict(rr=centers, nn=np.tile([0.0, 0.0, 1.0], (2, 1))), verbose=False
    )
    try:
        fwd = mne.make_forward_solution(
            info,
            trans=head_mri_t,
            src=src,
            bem=bem,
            meg=True,
            eeg=False,
            ignore_ref=True,
            verbose=False,
        )
    except RuntimeError as e:
        if "No points left" not in str(e):
            raise
        fwd = None
    if fwd is None or fwd["nsource"] != 2:
        raise ValueError("The eyes are outside the scalp surface.")

    rows = fwd["sol"]["row_names"]
    missing = [ch for ch in ch_names if ch not in rows]
    if missing:
        raise ValueError(
            "The eyes are reconstructed from MEG channels only, but the LCMV "
            f"filters use {missing}."
        )
    G = fwd["sol"]["data"][[rows.index(ch) for ch in ch_names]]

    # Project each eye's (x, y, z) lead fields onto its two orientations
    G = G.reshape(len(ch_names), 2, 3)
    L = np.einsum("cex,eox->ceo", G, orientations)
    return L.reshape(len(ch_names), 4)


def _scalp_bem(session: Session) -> mne.bem.ConductorModel:
    """Single-shell BEM solution of the scalp surface of the coregistration.

    Parameters
    ----------
    session : Session
        Files of the session.

    Returns
    -------
    bem : mne.bem.ConductorModel
        BEM solution in scaled MRI coordinates.
    """
    rr, tris = mne.read_surface(session.coreg.bet_outskin_surf_file)  # mm
    surf = dict(
        rr=rr,
        tris=tris.astype(int),
        np=len(rr),
        ntri=len(tris),
        coord_frame=FIFF.FIFFV_COORD_MRI,
    )
    model = mne.bem._surfaces_to_bem([surf], [FIFF.FIFFV_BEM_SURF_ID_BRAIN], [0.3])
    return mne.make_bem_solution(model, verbose=False)
