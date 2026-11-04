# PCU weights: what the literature says (5 Nov 2026)

Weights in use (`src/cctv/aggregate.py`): Car / Van / Pickup 1.0, Motorcycle 0.33, Bus 2.0, Truck 2.5, Tuktuk 0.75, Songthaew 1.5.

**Honest summary: no source found that gives PCU for Bangkok urban streets, and none for tuk-tuk or songthaew in Thailand.**
Published values depend on the road type, the traffic mix and the method, so cite them as a plausible range and
show that the results do not depend on the choice (`reports/robustness.md`).

| Vehicle | Our value | Published values found | Source |
|---|---|---|---|
| Car / pickup | 1.0 | 1.00 (reference class; Thai DOH highway studies fix pickups at 1.00) | [Kasem Bundit Eng. J. 2018, PCE on four-lane highways in Thailand](https://ph01.tci-thaijo.org/index.php/kbej/article/view/120338) |
| Motorcycle | 0.33 | 0.25–0.30 (Thai DOH-derived, highways); 0.2–0.4 (Indonesian HCM, MKJI 1997); 0.33 (UK RRL 1965, signalised junctions); up to ~1.0 in a review of 40 signalised-intersection studies | [Kasem Bundit](https://ph01.tci-thaijo.org/index.php/kbej/article/view/120338), [MKJI 1997 study](https://ejournal.undip.ac.id/index.php/mkts/article/view/12517), [Lee, Polak, Bell & Wigan, WCTR 2010](https://wctrs-society.com/wp-content/uploads/abstracts/lisbon/general/02981.pdf), [review of PCE at urban signalised intersections](https://research.itu.edu.tr/en/publications/passenger-car-equivalent-estimation-methods-at-urban-signalized-i/) |
| Heavy vehicles (bus / truck) | 2.0 / 2.5 | about 2.5 for heavy trucks (Thai DOH-derived); 1.3 for heavy vehicles (MKJI); 1.13–5.06 across the 40-study review | same sources |
| Tuk-tuk | 0.75 | 0.22–1.51 for three-wheelers (40-study review); counted with light vehicles at 1.0 in a JICA Siem Reap survey | [review](https://research.itu.edu.tr/en/publications/passenger-car-equivalent-estimation-methods-at-urban-signalized-i/), [JICA Siem Reap](https://openjicareport.jica.go.jp/pdf/12000220_03.pdf) |
| Songthaew | 1.5 | nothing found | (our assumption: a small bus / large pickup) |

## How to state it on the slide
"PCU weights are approximate values from published studies of other roads (motorcycle 0.25-0.5, heavy vehicles 1.3-3);
we found no Bangkok-specific values. Changing them within that range does not move the peak hours or the rain effect
(`reports/robustness.md`); the traffic index correlates 0.995 or more with the base index for every alternative set
except 'every vehicle = 1' (0.96)."

The motorcycle weight is the one that matters most for interpretation, because motorcycles are about 27% of the vehicles
in view and the rain effect is mostly a motorcycle effect.

## Not found (needs a Thai source)
* Department of Highways / Department of Rural Roads manuals (Thai-language), BMA traffic studies, Chulalongkorn or Kasetsart
  theses on urban arterials: ask the course TA or search the Chula ETD (digital.car.chula.ac.th) directly.
* Values for songthaew and tuk-tuk in Thailand.
