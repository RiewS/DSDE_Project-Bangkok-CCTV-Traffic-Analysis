# Pre-registration: do nearby places explain camera rhythms? (written 5 Nov 2026, before the new OSM data was scraped)

New scrape: OpenStreetMap places within 500 m of each camera (schools, universities, hospitals, malls, rail stations, bus stops) plus distance to the centre (Siam).
Outcomes (per camera, daytime, same camera compared with itself, weekdays = Mon-Thu because Fri 28 Aug is an outlier):

* O1 weekend ratio = log(weekend PCU / Mon-Thu PCU), hours 09-17
* O2 morning bump = log(index 07-08 / index 11-14), Mon-Thu
* O3 motorcycle weekend ratio = log(weekend motorcycles / Mon-Thu motorcycles), hours 09-17

Model: OLS `outcome ~ log1p(count) + lanes + road class`, HC3 errors, 100 cameras. Two-sided p, Holm-corrected over H1-H4.

| # | Hypothesis (direction fixed in advance) | Outcome | Why |
|---|---|---|---|
| H1 | More schools/kindergartens near the camera -> larger morning bump (+) | O2 | school run |
| H2 | More malls/department stores -> higher weekend ratio (+) | O1 | weekend leisure trips |
| H3 | Hospital within 500 m -> higher weekend ratio (+) | O1 | hospitals do not close at weekends |
| H4 | More offices (300 m, already scraped) -> lower weekend ratio (-) | O1 | commuting |

Exploratory (not corrected, reported as such): rail station within 500 m, distance to Siam, bus stops, universities, motorcycle ratio (O3) for H2/H4.

Reading rule: a hypothesis counts as supported only if it survives Holm AND keeps its sign when the 5 largest-influence cameras are dropped.
Everything else is reported as "not supported". With 100 cameras and one week, nulls are the likely outcome and are reported as such.
