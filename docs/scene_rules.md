# How a scene is made, and the rules behind it

The rules are in `templates/e1_ig.yaml`; this page explains them section by section. Each scene makes its own
random draws from them, all decided by the seed.

## 1. Terrain (`terrain`)

Infinigen generates rock outcrops, ledges and eroded slopes. `ground_m` is the base height of the seabed and
`mountain_m` the range of the relief added to it, so the seabed ends up shallower than `ground_m` in places.

## 2. Habitats (`habitat`)

There are seven: kelp forest, urchin barren, bare rock, gravel, sand, mud and shell bed.

- **How common:** `prevalence` is the share of the survey area.
- **Where:** each habitat prefers certain terrain: sediment in hollows and on gentle slopes; kelp, urchins and bare rock
  on high, steep or rugged ground. `signs` lists the allowed preferences; every scene picks one or two per habitat, with
  random weights. In 12 % of the scenes (`atypical_prob`) the preferences are fully random, as a surprise.
- **How strictly:** `--strength` sets how much the terrain decides compared with chance. With `none`, habitats ignore the
  terrain.
- **Patch size:** `noise_corr_m` (larger = bigger patches) and `min_patch_m2`.
- **Shell bed** is special: small patches with only a weak link to the terrain, meant to be found by their appearance.

<details>
<summary>The formula</summary>

Each habitat *h* gets a score at every point, and the highest score wins:

`u_h = beta · Σ_k w_hk c_k + b_h + sigma · eps_h`

- `c_k`: depth, slope, relative height (BPI) over 5 m and 25 m, and ruggedness of the bare rock, standardised
- `w_hk`: the scene's random weights
- `beta`: 3 (strong), 1 (weak) or 0 (none)
- `b_h`: set automatically so that the shares match `prevalence`
- `eps_h`: smooth random noise
</details>

## 3. Objects

- **`objects`:** coral colonies (the *targets*) and boulders (*look-alikes*, or distractors), with their number, size
  and preferred places.
- **`anomalies`:** tyre, wheel rim, vase and plastic bag. Rare: on average one per survey area, in any habitat.
- **`dressing`:** everything small and numerous (kelp, urchins, seaweed, small corals, shells, crabs, stones), as a
  number per m² in each habitat, and the mix of assets.

## 4. Seabed look

- **`sediment_layer`:** sand, mud, gravel and shell ground are a separate surface draped over the rock. It fills hollows
  and leaves taller rocks exposed. Each scene draws one photo texture per sediment from `pool`.
- **`contact_zone`:** next to rock, the sediment is darker and coarser, with pebbles and shells.
- **`rock_variation`:** colour patches, crusts and silt on the rock, and lichen-like growth on boulders in half of the
  scenes.

## 5. Underwater camera

The test images use a down-looking camera with two lamps, in greenish coastal water. The settings are at the top of
`seabed_scenes/auv_rig.py`.

## Assets

`assets/catalogue.yaml` lists every asset and how it is made. To add an Infinigen asset: add a line there, run
`.venv/bin/python tools/setup_assets.py --only <id>`, and use its id in the template. Adding a Poly Haven asset also
needs an entry in `assets/polyhaven.lock.yaml`.

## How repeatable is a scene?

Every random choice comes from the seed, so the same seed, template, assets and program versions give the same scene.
There are two small exceptions: the lichen on boulders grows a little differently each time, and rendered images can
differ slightly between graphics cards.
