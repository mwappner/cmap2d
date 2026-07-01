Examples:
  - countries with putple-red-black-white
  - tissue with some map, using the show dots on cbar map feature
  - all map construction methods


---------------------------------

Features:
- Function to show map in use:
  - voronoi tissue
  - countries
  - scatter
  - colormap map representation

- Four color constructor (two color is a special case of this with two corners being black and white)

- Add one categorical axis (hue: categorical; brightness: continuos)?

- Add maps from https://kops.uni-konstanz.de/server/api/core/bitstreams/4e47f02e-fd9d-4317-90b4-78dd2a6c43b0/content

- Add `_f` to swap U and V channels (for named cmaps such as "CR", this can be archive by exposing a new name "RC", so `_f` would only be used for named cmaps collected form literature)
- Add `_r` to flip direction of V and U axes (come up with a way to do it for only one axis?)