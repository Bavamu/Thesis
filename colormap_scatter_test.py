import matplotlib.pyplot as plt
import numpy as np

from matplotlib import cm
import matplotlib.cbook as cbook
import matplotlib.colors as colors

N = 10
X, Y = np.mgrid[-3:3:complex(0, N), -2:2:complex(0, N)]

# A low hump with a spike coming out of the top right.  Needs to have
# z/colour axis on a log scale, so we see both hump and spike. A linear
# scale only shows the spike.
Z1 = np.exp(-X**2 - Y**2)
Z2 = np.exp(-(X * 10)**2 - (Y * 10)**2)
Z = Z1 + 50 * Z2 + 100

## COLORMESH
# fig, ax = plt.subplots(2, 1)
# pcm = ax[0].pcolor(X, Y, Z,
#                    norm=colors.LogNorm(vmin=Z.min(), vmax=Z.max()),
#                    cmap='PuBu_r', shading='auto')
# fig.colorbar(pcm, ax=ax[0], extend='max')

# pcm = ax[1].pcolor(X, Y, Z, cmap='PuBu_r', shading='auto')
# fig.colorbar(pcm, ax=ax[1], extend='max')
# fig.savefig('colormap_scatter_test.jpg')

## SCATTER
# fig, ax = plt.subplots(2, 1)
# pcm = ax[0].scatter(X, Y, c = Z,
#                    norm=colors.LogNorm(vmin=Z.min(), vmax=Z.max()),
#                    cmap='PuBu_r')
# fig.colorbar(pcm, ax=ax[0], extend='max')

# pcm = ax[1].scatter(X, Y, c = Z, cmap='PuBu_r')
# fig.colorbar(pcm, ax=ax[1], extend='max')
# fig.savefig('colormap_scatter_test.png')

## SCATTER with cmocean
import cmocean.cm as ocm
from scipy.stats import zscore

fig, ax = plt.subplots(2, 1)

# Log norm doesnt work with negative values
#Z = (Z-np.mean(Z)) / np.std(Z)
# pcm = ax[0].scatter(X, Y, c = Z,
#                    norm=colors.LogNorm(vmin=Z.min(), vmax=Z.max()),
#                    cmap=ocm.thermal)

Z = Z - np.min(Z) + 1e-10  # Shift Z to be positive for LogNorm
pcm = ax[0].scatter(X, Y, c = Z,
                   norm=colors.LogNorm(vmin=Z.min(), vmax=Z.max()),
                   cmap=ocm.thermal)

# Centered norm: Z-scale data
# Z = (Z-np.mean(Z)) / np.std(Z)
# pcm = ax[0].scatter(X, Y, c = Z,
#                    norm=colors.CenteredNorm(),
#                    cmap=ocm.thermal)
fig.colorbar(pcm, ax=ax[0], extend='max')

pcm = ax[1].scatter(X, Y, c = Z, cmap=ocm.thermal)
fig.colorbar(pcm, ax=ax[1], extend='max')
fig.savefig('colormap_scatter_test.png')

## 