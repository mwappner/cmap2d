Examples:
  - countries with putple-red-black-white
  - voronoi tissue with some map, using the show dots on cbar map feature

How do we do this without forcing a bunch of heavy dependencies?

---------------------------------

Features:
- Function to show map in use:
  - voronoi tissue
  - countries
  - scatter
  - colormap map representation
  
- desaturate/lighten etc. What transformations make sense here? Basically, I want to be able to emulate thins like setting alpha=0.5 on a white/black baground. These would be implemented as constructor methods like `reversed_u` and `with_bounds`, returning a new instance of the cmap.

- Four color constructor: define colors for the four conrners and do a perceptual average over them. Sounds similar to what the two-color constuctor does, where that one is using a kind of four-corner one with the two main colors in oposite (0, 1) and (1, 0) corners, uses `background` in the (0, 0) corner and the scaled sum in the (1, 1) corner.

- Add maps from https://kops.uni-konstanz.de/server/api/core/bitstreams/4e47f02e-fd9d-4317-90b4-78dd2a6c43b0/content

- Add one categorical axis (hue: categorical; brightness: continuos)? Maybe that's out of scope. It's mostly a nicety: rather than doing something like `cmaps = 'Reds', 'Greens', 'Blues'` and index inot that with the categorical axis, this would generate a set amount of categorical colors (maybe from a cube? any categorical cmap should do) and add a saturation/lightness gradient to each of those to build cmaps. I think this is probably a completely different api.
