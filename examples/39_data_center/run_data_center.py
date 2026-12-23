"""Run script for the data center example.

Runs two grid-connected data center configurations driven by the same hourly
AI training compute load profile:

- ``data_center.yaml``: the simple data center model, where electricity demand is
  the compute load scaled by an electrical efficiency plus a proportional cooling load.
- ``data_center_pue_wue.yaml``: the PUE/WUE data center model, where PUE and WUE are
  looked up from the IECC climate zone of the site and the selected cooling configuration.
"""

import os
from pathlib import Path

from h2integrate import H2IntegrateModel, load_yaml


os.chdir(Path(__file__).parent)

# Hourly compute load profile (MW) for an AI training workload
compute_load_profile = load_yaml("compute_load_profile.yaml")["hourly_power_MW"]

# Simple data center model
h2i_simple = H2IntegrateModel("data_center.yaml")
h2i_simple.setup()
h2i_simple.prob.set_val("data_center.compute_load_demand", compute_load_profile, units="MW")
h2i_simple.run()
h2i_simple.post_process()

# PUE/WUE data center model
h2i_pue_wue = H2IntegrateModel("data_center_pue_wue.yaml")
h2i_pue_wue.setup()
h2i_pue_wue.prob.set_val("data_center.compute_load_demand", compute_load_profile, units="MW")
h2i_pue_wue.run()
h2i_pue_wue.post_process()

climate_zone = h2i_pue_wue.prob.get_val("data_center.climate_zone")
pue = h2i_pue_wue.prob.get_val("data_center.power_usage_effectiveness")[0]
wue = h2i_pue_wue.prob.get_val("data_center.water_usage_effectiveness")[0]
print(f"PUE/WUE model: climate zone {climate_zone}, PUE = {pue:.2f}, WUE = {wue:.2f} L/kWh")

for name, h2i in [("Simple", h2i_simple), ("PUE/WUE", h2i_pue_wue)]:
    electricity = h2i.prob.get_val("data_center.electricity_consumed", units="MW").sum()
    water = h2i.prob.get_val("data_center.water_consumed", units="galUS/h").sum()
    lcoc = h2i.prob.get_val("finance_subgroup_compute_load.LCOC", units="USD/(MW*h)")[0]
    print(
        f"{name} model: grid electricity = {electricity / 1e3:,.1f} GWh/yr, "
        f"water = {water / 1e6:,.1f} Mgal/yr, LCOC = ${lcoc:,.2f}/MWh"
    )
