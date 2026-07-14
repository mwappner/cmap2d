- Add maps from https://kops.uni-konstanz.de/server/api/core/bitstreams/4e47f02e-fd9d-4317-90b4-78dd2a6c43b0/content

- Add one categorical axis (hue: categorical; brightness: continuos)? Maybe that's out of scope. It's mostly a nicety: rather than doing something like `cmaps = 'Reds', 'Greens', 'Blues'` and index inot that with the categorical axis, this would generate a set amount of categorical colors (maybe from a cube? any categorical cmap should do) and add a saturation/lightness gradient to each of those to build cmaps. I think this is probably a completely different api.
