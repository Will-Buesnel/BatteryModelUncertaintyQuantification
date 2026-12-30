""" Any miscellaneous utility functions that don't fit anywhere else. """
import jax
import matplotlib.pyplot as plt

def set_rcparams_defaults(width_in: float =  (455.24411 / 72.27) * 0.25, height_in: float = (455.24411 / 72.27) * 0.25*0.618) -> None:
    """ Set matplotlib defaults for figures. 
    rcparams has to be the matplotlib rcParams dictionary, which can be accessed via plt.rcParams or matplotlib.rcParams.
    width_in and height_in are the width and height of the figure in inches.
    """

    plt.rcParams.update({
    "font.size": 7,          # default for everything
    "axes.titlesize": 7,
    "axes.labelsize": 7,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 6,
    "figure.figsize": (width_in, height_in)
    })
    plt.rcParams.update({
        "savefig.dpi": 300,          # only matters for raster formats
        "pdf.fonttype": 42,          # embed TrueType fonts
        "font.family": "serif",      # match LaTeX if desired
    })


def get_path_to_folder(folder_name: str) -> str:
    """ Get the path to a folder in the project. 
    This assumes that the folder name is unique in the project. If there are multiple folders with the same name, this will return the first one it finds."""
    import os
    for root, dirs, files in os.walk(os.getcwd()):
        if folder_name in dirs:
            return os.path.join(root, folder_name)
    raise FileNotFoundError(f"Folder {folder_name} not found in project.")