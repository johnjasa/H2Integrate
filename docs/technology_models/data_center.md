# Data Center Models

H2Integrate includes two data center model pairs, implemented in
{mod}`h2integrate.converters.data_center`. Both produce a `compute_load` commodity (in MW)
and calculate the electricity and water the data center consumes to serve a compute
load profile. An example that runs both model pairs with an hourly AI training workload
is provided in `examples/38_data_center/`. This AI training workload is based on data from
NLR's DIPLOEE tool [^garg2026].

| Model | Type | Description |
| --- | --- | --- |
| `DataCenterPerformanceModel` | Performance | Electricity demand from a compute electrical efficiency and a cooling load ratio |
| `DataCenterCostModel` | Cost | CapEx, fixed OpEx, and variable OpEx per MWh of compute load |
| `DataCenterPUEWUEPerformanceModel` | Performance | Electricity and water demand from Power Usage Effectiveness (PUE) and Water Usage Effectiveness (WUE) |
| `DataCenterPUEWUECostModel` | Cost | CapEx and fixed OpEx |

## Inputs, outputs, and supply limits

Both performance models share the same inputs and outputs. The compute load demand
(`compute_load_demand`, set by `demand_profile_mw` in the config) is first capped at the data
center capacity (`system_capacity_mw`). The electricity and water needed to serve that load
are reported as `electricity_demand` and `water_demand`.

The load actually served (`compute_load_out`) is then limited at each timestep by the
available `electricity_in` and `water_in`. Both supplies must be connected: a shortage of
either one reduces the compute load, and the consumption of both (`electricity_consumed` and
`water_consumed`) follows the served load. The shortfall of each supply is reported as
`unmet_electricity_demand` and `unmet_water_demand`. Water is not required when the water
intensity is zero.

The cost models do not include electricity or water costs. Those come from the technologies
that supply them, for example a feedstock model for each:

```yaml
technology_interconnections:
  - [grid_feedstock, data_center, electricity, cable]
  - [water_feedstock, data_center, water, pipe]
```

To buy electricity with a grid model instead, connect `electricity_demand` to the grid's
`electricity_set_point` and the grid's electricity back to the data center. This creates a
loop that H2Integrate resolves with a nonlinear solver. ProFAST may warn about a zero
capacity factor on the first solver iteration, before any electricity has been delivered.

## Simple Data Center Model

### Performance

`DataCenterPerformanceModel` calculates the total electricity demand as the compute load
scaled by the compute electrical efficiency, plus a cooling load proportional to the
electrical compute load:

```{math}
P_{\text{elec}} = \frac{P_{\text{compute}}}{\eta_{\text{compute}}} \left(1 + r_{\text{cooling}}\right)
```

where $\eta_{\text{compute}}$ is `compute_electrical_efficiency` (greater than 0 and at most 1)
and $r_{\text{cooling}}$ is `cooling_load_ratio`. Water demand is the compute load multiplied by
`water_use_gal_per_mwh`.

### Cost

`DataCenterCostModel` calculates:

- CapEx: `capex_per_mw` $\times$ `system_capacity_mw`
- Fixed OpEx: `fixed_opex_per_mw_per_year` $\times$ `system_capacity_mw`
- Variable OpEx: `variable_opex_per_mwh` $\times$ annual compute load served (MWh)

## PUE/WUE Data Center Model

### Performance

`DataCenterPUEWUEPerformanceModel` uses two industry-standard efficiency metrics to determine
facility power and water use from a compute IT workload:

- **Power Usage Effectiveness (PUE)**: total facility power divided by IT equipment power.
- **Water Usage Effectiveness (WUE)**: water consumed in liters per kWh of IT energy.

```{math}
P_{\text{facility}} = P_{\text{IT}} \times \text{PUE}
```

```{math}
\dot{V}_{\text{water}} = P_{\text{IT}} \times \text{WUE}
```

The values used are reported in the `power_usage_effectiveness` and
`water_usage_effectiveness` outputs. PUE and WUE can be provided in one of three ways:

1. **Directly**: supply both `pue` and `wue`.
2. **By climate zone**: supply an IECC `climate_zone` (for example, `"4A"`), and PUE/WUE
   are looked up from the climate- and technology-specific estimates of
   Lei and Masanet (2022) [^lei2022] and Lei et al. (2025) [^lei2025].
3. **By site location**: supply none of the above, and connect the site location to the data
   center. The IECC climate zone is determined from the site `latitude` and `longitude` using
   the [`eeweather`](https://github.com/openeemeter/eeweather) package. Because these are
   model inputs, the location can be varied in a design of experiments.

```yaml
site_to_tech_connections:
  - [site, data_center, latitude]
  - [site, data_center, longitude]
```

For options 2 and 3, `efficiency_level` selects the 5th-percentile (`"efficient"`) or
95th-percentile (`"inefficient"`) estimates. The cooling configuration can be set with
`cooling_configuration`:

| Case | Size category | Cooling configuration |
| --- | --- | --- |
| 1 | Large-scale | Airside economizer + adiabatic cooling + (water-cooled chiller) |
| 2 | Large-scale | Waterside economizer + (water-cooled chiller) |
| 3 | Midsize | Airside economizer + (water-cooled chiller) |
| 4 | Midsize | Waterside economizer + (water-cooled chiller) |
| 5 | Midsize | Water-cooled chiller |
| 6 | Midsize | Airside economizer + (air-cooled chiller) |
| 7 | Midsize | Air-cooled chiller |
| 8 | Small | Water-cooled chiller |
| 9 | Small | Air-cooled chiller |
| 10 | Small | Direct expansion system |
| 11 | Large-scale or midsize | Direct-to-chip liquid loop + dry cooling + adiabatic cooling + (air-cooled chiller) |
| 12 | Large-scale or midsize | Direct-to-chip liquid loop + waterside economizer + (water-cooled chiller) |

If `cooling_configuration` is not set, the configuration with the lowest PUE (or lowest WUE
when `optimize_for: wue`) is selected automatically. Providing `size_sqft` restricts the
automatic selection to configurations valid for that size category: large-scale
(> 20,000 sqft), midsize (1,000 - 20,000 sqft), or small (< 1,000 sqft).

### Cost

`DataCenterPUEWUECostModel` calculates:

- CapEx: `capex_per_mw` $\times$ `system_capacity_mw`
- Fixed OpEx: `fixed_opex_per_mw_per_year` $\times$ `system_capacity_mw`

[^garg2026]: Garg, A., Long, N., Vercellino, R., & Van Geet, O. (2026). Integrating Data
Centers at the Edge: Addressing Growth and Interconnection Challenges. https://www.aceee.org/wp-content/uploads/2026/08/integrating-data-centers-at-the-edge-addressing.pdf.

[^lei2022]: Lei, N., and Masanet, E. "Climate- and technology-specific PUE and WUE
estimations for U.S. data centers using a hybrid statistical and thermodynamics-based
approach." *Resources, Conservation and Recycling* 182 (2022): 106323.

[^lei2025]: Lei, N., Lu, J., Shehabi, A., and Masanet, E. "The water use of data center
workloads: A review and assessment of key determinants." *Resources, Conservation and
Recycling* 219 (2025): 108310.
