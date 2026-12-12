"""Algal bloom segmentation for Sentinel-2 imagery with a fine-tuned SAM2.

Follows the GRIME AI workflow (annotate -> fine-tune SAM2 -> segment), adapted
for multispectral satellite scenes: training masks are bootstrapped from
spectral bloom indices instead of hand annotation.
"""

__version__ = "0.1.0"
