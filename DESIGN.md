# StudPerf design notes

- Layout: white workspace, black sidebar, open sections divided by thin rules.
- Colour: black #000000, charcoal #262626, grey #5C5C5C, light grey #E0E0E0, white #FFFFFF, muted red #9E3B3B.
- Muted red marks fail or risk in charts, and the selected control in the interface. Pass is charcoal.
- Pass and fail are also told apart by words, hatching, marker shape or line style.
- Type: Source Serif 4 for headings and IBM Plex Sans for reading text on the main pages. Charts use Arial so labels are measured correctly.
- Navigation: six pages (Predict, Understand the probability, Explore the data, Check model quality, Read the method, Research evidence).
- Theme lives in `src/ui.py`; every chart lives in `src/charts.py`.
