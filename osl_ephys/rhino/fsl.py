"""FSL: finding and setting up an installation, and opening files in fsleyes."""

from __future__ import annotations

import logging
import os
import nibabel as nib
from osl_ephys.utils.misc import system_call

logger = logging.getLogger("osl_ephys")

# Where FSL is usually installed, tried when FSLDIR is not set
FSL_LOCATIONS = ("~/fsl", "/usr/local/fsl", "/opt/fsl")


def setup_fsl(directory):
    """Use the FSL installation in ``directory``.

    Sets ``FSLDIR`` (unless it is set already), puts FSL's commands on the
    ``PATH`` and sets ``FSLOUTPUTTYPE`` to ``NIFTI_GZ`` (unless it is set).

    Parameters
    ----------
    directory : str
        Path to the FSL installation, e.g. ``~/fsl``.
    """
    os.environ.setdefault("FSLDIR", os.path.abspath(os.path.expanduser(str(directory))))
    fsldir = os.environ["FSLDIR"]
    # FSL 6.0.6 and later keep the commands meant for the PATH in share/fsl/bin
    # (bin also holds FSL's own Python); older versions in bin
    bin_dir = os.path.join(fsldir, "share", "fsl", "bin")
    if not os.path.isdir(bin_dir):
        bin_dir = os.path.join(fsldir, "bin")
    path = os.environ.get("PATH", "")
    if bin_dir not in path.split(os.pathsep):
        os.environ["PATH"] = bin_dir + (os.pathsep + path if path else "")
    os.environ.setdefault("FSLOUTPUTTYPE", "NIFTI_GZ")


def check_fsl():
    """Make sure FSL can be used.

    Uses ``FSLDIR`` if it is set, otherwise the first FSL installation found
    in :data:`FSL_LOCATIONS`.

    Raises
    ------
    RuntimeError
        If FSL cannot be found.
    """
    if "FSLDIR" in os.environ:
        setup_fsl(os.environ["FSLDIR"])
        return
    for location in FSL_LOCATIONS:
        directory = os.path.expanduser(location)
        if os.path.isfile(os.path.join(directory, "etc", "fslversion")):
            setup_fsl(directory)
            logger.info(
                f"Using the FSL installation in {directory} (FSLDIR is not set)"
            )
            return
    raise RuntimeError(
        "This step needs FSL, but FSLDIR is not set and FSL is not in "
        f"{', '.join(FSL_LOCATIONS)}. Install FSL, or tell osl-ephys where it is "
        "with osl_ephys.rhino.setup_fsl('/path/to/fsl') or by setting FSLDIR."
    )


def fsleyes(image_list):
    """Displays list of niftii's using external command line call to fsleyes.

    Parameters
    ----------
    image_list : string | tuple of strings
        Niftii filenames or tuple of niftii filenames

    Examples
    --------
    fsleyes(image)
    fsleyes((image1, image2))
    """

    # Check if image_list is a single file name
    if isinstance(image_list, str):
        image_list = (image_list,)

    cmd = "fsleyes "
    for img in image_list:
        cmd += img
        cmd += " "
    cmd += "&"

    system_call(cmd, verbose=True)


def fsleyes_overlay(background_img, overlay_img):
    """Displays overlay_img and background_img using external command line call to fsleyes.

    Parameters
    ----------
    background_img : string
        Background niftii filename
    overlay_img : string
        Overlay niftii filename
    """
    if type(background_img) is str:
        if background_img == "mni":
            mni_resolution = int(nib.load(overlay_img).header.get_zooms()[0])
            background_img = os.path.join(
                os.environ["FSLDIR"],
                "data/standard/MNI152_T1_{}mm_brain.nii.gz".format(mni_resolution),
            )
        elif background_img[0:3] == "mni":
            mni_resolution = int(background_img[3])
            background_img = os.path.join(
                os.environ["FSLDIR"],
                "data/standard/MNI152_T1_{}mm_brain.nii.gz".format(mni_resolution),
            )

    cmd = "fsleyes {} --volume 0 {} --alpha 100.0 --cmap red-yellow --negativeCmap blue-lightblue --useNegativeCmap &".format(
        background_img, overlay_img
    )
    system_call(cmd)
