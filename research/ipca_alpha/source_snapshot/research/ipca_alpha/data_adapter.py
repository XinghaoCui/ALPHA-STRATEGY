"""Process-local production module binding; no production files are changed."""
import sys
from config import ROOT, PATHS
sys.path.insert(0, str(ROOT))

def bind():
    import data_loader as dl
    dl.CRSP_PATH = PATHS["crsp"]
    dl.FF_PATH = PATHS["ff"]
    dl.COMP_FUNDA_PATH = PATHS["annual"]
    dl.COMP_FUNDQ_PATH = PATHS["quarterly"]
    dl.COMP_LINK_PATH = PATHS["link"]
    return dl
