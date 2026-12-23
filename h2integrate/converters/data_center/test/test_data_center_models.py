import numpy as np
import pytest
import openmdao.api as om
from pytest import fixture

from h2integrate.converters.data_center import (
    DataCenterCostModel,
    DataCenterPUEWUECostModel,
    DataCenterPerformanceModel,
    DataCenterPUEWUEPerformanceModel,
)


@fixture
def data_center_performance_params():
    """Data Center performance parameters."""
    tech_params = {
        "system_capacity_mw": 100,
        "compute_electrical_efficiency": 0.92,
        "cooling_load_ratio": 0.2,
        "water_use_gal_per_mwh": 1200,
        "demand_profile_mw": 100.0,
    }
    return tech_params


@fixture
def data_center_cost_params():
    """Data Center cost parameters."""
    cost_params = {
        "capex_per_mw": 10e6,  # $/MW
        "fixed_opex_per_mw_per_year": 5.6e6,  # $/MW/year
        "variable_opex_per_mwh": 50,  # $/MWh
        "system_capacity_mw": 100,  # MW
        "cost_year": 2023,
    }
    return cost_params


@fixture
def plant_config():
    """Fixture to get plant configuration."""
    return {
        "plant": {
            "plant_life": 30,
            "simulation": {
                "n_timesteps": 8760,
                "dt": 3600,
            },
        },
    }


@pytest.mark.regression
def test_data_center_performance(plant_config, data_center_performance_params, subtests):
    """Test Data Center performance model with typical operating conditions."""
    tech_config_dict = {
        "model_inputs": {
            "performance_parameters": data_center_performance_params,
        }
    }

    system_capacity = data_center_performance_params["system_capacity_mw"]

    # Create a simple compute demand input profile (constant 100MW/h for 100 MW plant)
    compute_load_demand = np.full(8760, system_capacity)  # MW
    # MW, accounting for 92% efficiency (100 MW / 0.92) and 20% additional cooling load
    electrical_compute_load_demand = (
        compute_load_demand / data_center_performance_params["compute_electrical_efficiency"]
    )
    electricity_in = np.full(
        8760,
        (
            electrical_compute_load_demand
            + electrical_compute_load_demand * data_center_performance_params["cooling_load_ratio"]
        ),
    )
    water_in = np.full(8760, 1e6)

    prob = om.Problem()
    perf_comp = DataCenterPerformanceModel(
        plant_config=plant_config,
        tech_config=tech_config_dict,
    )

    prob.model.add_subsystem("data_center_perf", perf_comp, promotes=["*"])
    prob.setup()

    # Set the compute load demand input
    prob.set_val("compute_load_demand", compute_load_demand)
    prob.set_val("electricity_in", electricity_in)
    prob.set_val("water_in", water_in)
    prob.run_model()

    with subtests.test("Data Center Unmet Electricity Demand Output"):
        # Check that there is zero unmet electricity demand since the input is sufficient
        unmet_electricity_demand = prob.get_val("unmet_electricity_demand", units="MW")
        expected_output = [0.0] * plant_config["plant"]["simulation"]["n_timesteps"]
        assert pytest.approx(unmet_electricity_demand, rel=1e-6) == expected_output

    with subtests.test("Data Center Compute Load Output"):
        # Check compute load output is equal to the system capacity
        compute_load_out = prob.get_val("compute_load_out", units="MW")
        expected_output = [system_capacity] * plant_config["plant"]["simulation"]["n_timesteps"]
        assert pytest.approx(compute_load_out, rel=1e-6) == expected_output

    with subtests.test("Data Center Water usage"):
        # Check water usage
        water_consumed = prob.get_val("water_consumed", units="galUS/h")
        expected_output = (
            compute_load_demand * data_center_performance_params["water_use_gal_per_mwh"]
        )
        assert pytest.approx(water_consumed, rel=1e-6) == expected_output


@pytest.mark.unit
def test_data_center_cost(plant_config, data_center_cost_params, subtests):
    """Test Data Center cost model CapEx and OpEx calculations."""
    tech_config_dict = {"model_inputs": {"cost_parameters": data_center_cost_params}}

    prob = om.Problem()
    prob.model.add_subsystem(
        "data_center_cost",
        DataCenterCostModel(plant_config=plant_config, tech_config=tech_config_dict),
        promotes=["*"],
    )
    prob.setup()

    # Constant 80 MW compute load over 8760 h -> 700,800 MWh
    prob.set_val("annual_compute_load_produced", np.full(30, 700_800.0), units="MW*h/year")
    prob.run_model()

    with subtests.test("Data Center CapEx"):
        # 10e6 $/MW * 100 MW
        assert prob.get_val("CapEx", units="USD")[0] == pytest.approx(1.0e9)

    with subtests.test("Data Center fixed OpEx"):
        # 5.6e6 $/MW/yr * 100 MW
        assert prob.get_val("OpEx", units="USD/year")[0] == pytest.approx(5.6e8)

    with subtests.test("Data Center variable OpEx"):
        # 50 $/MWh * 700,800 MWh/yr
        assert prob.get_val("VarOpEx", units="USD/year") == pytest.approx(np.full(30, 3.504e7))


# ---------------------------------------------------------------------------
# PUE/WUE data-center model
# ---------------------------------------------------------------------------


def _pue_wue_plant_config(n_timesteps=24):
    return {
        "plant": {
            "plant_life": 30,
            "simulation": {"n_timesteps": n_timesteps, "dt": 3600},
        },
    }


def _pue_wue_perf_config(**overrides):
    params = {
        "demand_profile_mw": [1.0] * 24,
        "system_capacity_mw": 1.0,
        "pue": 1.4,
        "wue": 1.0,
        "cooling_configuration": 5,  # midsize water-cooled chiller
    }
    params.update(overrides)
    return {"model_inputs": {"performance_parameters": params}}


def _pue_wue_cost_config(**overrides):
    params = {
        "cost_year": 2022,
        "system_capacity_mw": 1.0,
        "capex_per_mw": 10_000_000.0,
        "fixed_opex_per_mw_per_year": 100_000.0,
    }
    params.update(overrides)
    return {"model_inputs": {"cost_parameters": params}}


def _build_pue_wue_perf(plant_config, tech_config):
    prob = om.Problem()
    prob.model.add_subsystem(
        "dc",
        DataCenterPUEWUEPerformanceModel(plant_config=plant_config, tech_config=tech_config),
        promotes=["*"],
    )
    prob.setup()
    prob.set_val("electricity_in", np.full(24, 10.0), units="MW")
    prob.set_val("water_in", np.full(24, 1000.0), units="galUS/h")
    return prob


def _climate_zone_perf_config(**overrides):
    """PUE/WUE performance config that omits pue/wue in favor of climate_zone lookup."""
    params = {
        "demand_profile_mw": [1.0] * 24,
        "system_capacity_mw": 1.0,
        "climate_zone": "6A",
    }
    params.update(overrides)
    return {"model_inputs": {"performance_parameters": params}}


@pytest.mark.unit
class TestDataCenterPUEWUEClimateZoneLookup:
    """PUE and WUE are looked up from the climate zone when the user omits pue/wue."""

    def _run(self, **overrides):
        prob = _build_pue_wue_perf(_pue_wue_plant_config(), _climate_zone_perf_config(**overrides))
        prob.run_model()
        return (
            prob.get_val("power_usage_effectiveness")[0],
            prob.get_val("water_usage_effectiveness")[0],
            prob.get_val("cooling_configuration"),
        )

    def test_climate_zone_sets_pue_wue(self):
        """Supplying only climate_zone looks up pue/wue."""
        pue, wue, cooling_configuration = self._run(cooling_configuration=5)
        # Case 5, 6A, efficient (5th quantile) → PUE=1.46, WUE=2.39
        assert pue == pytest.approx(1.46)
        assert wue == pytest.approx(2.39)
        assert cooling_configuration == 5

    def test_climate_zone_autoselects_cooling_configuration(self):
        """Without an explicit cooling_configuration, the best case is chosen and reported."""
        pue, wue, cooling_configuration = self._run()
        # 6A efficient, optimize_for="pue" (default), no size filter → case 12 (PUE=1.05).
        assert cooling_configuration == 12
        assert pue == pytest.approx(1.05)
        assert wue == pytest.approx(1.56)

    def test_climate_zone_size_filter(self):
        """size_sqft restricts the auto-selection to the correct size category."""
        pue, _, cooling_configuration = self._run(size_sqft=500.0)
        # 6A small (cases 8-10) efficient, optimize_for="pue" → case 9 (PUE=1.65).
        assert cooling_configuration == 9
        assert pue == pytest.approx(1.65)


@pytest.mark.unit
class TestDataCenterPUEWUELatLonLookup:
    """``determine_iecc_climate_zone`` is used when the user omits ``climate_zone``."""

    def _build(self):
        """PUE/WUE model with no pue/wue and no climate zone."""
        params = {
            "demand_profile_mw": [1.0] * 24,
            "system_capacity_mw": 1.0,
            "cooling_configuration": 5,
        }
        return _build_pue_wue_perf(
            _pue_wue_plant_config(), {"model_inputs": {"performance_parameters": params}}
        )

    def test_latlon_inputs_drive_climate_zone(self):
        """Latitude/longitude inputs drive the lookup and can be changed between runs."""
        prob = self._build()

        # Duluth, MN → IECC climate zone 7 (no moisture-regime suffix).
        prob.set_val("latitude", 46.7867, units="deg")
        prob.set_val("longitude", -92.1005, units="deg")
        prob.run_model()
        assert prob.get_val("climate_zone") == "7"
        # Case 5, zone 7, efficient (5th quantile) → PUE=1.46, WUE=2.37
        assert prob.get_val("power_usage_effectiveness")[0] == pytest.approx(1.46)
        assert prob.get_val("water_usage_effectiveness")[0] == pytest.approx(2.37)

        # Miami, FL → IECC climate zone 1A
        prob.set_val("latitude", 25.79, units="deg")
        prob.set_val("longitude", -80.29, units="deg")
        prob.run_model()
        assert prob.get_val("climate_zone") == "1A"

    def test_unconnected_site_raises(self):
        """Without pue/wue, climate_zone, or a site lat/lon, the model raises a clear error."""
        prob = self._build()
        with pytest.raises(ValueError, match="site_to_tech_connections"):
            prob.run_model()


@pytest.mark.unit
@pytest.mark.parametrize(
    "name,value",
    [
        ("climate_zone", "9Z"),
        ("efficiency_level", "average"),
        ("cooling_configuration", 13),
        ("optimize_for", "babadook"),
        ("size_sqft", -1.0),
    ],
)
def test_data_center_pue_wue_invalid_inputs(name, value):
    tech_config = _climate_zone_perf_config(**{name: value})
    with pytest.raises(ValueError, match=name):
        _build_pue_wue_perf(_pue_wue_plant_config(), tech_config)


# Electricity (MW) and water (galUS/h) needed per MW of compute load by each performance model
_SIMPLE_PARAMS = {
    "demand_profile_mw": 1.0,
    "system_capacity_mw": 1.0,
    "compute_electrical_efficiency": 0.8,
    "cooling_load_ratio": 0.2,
    "water_use_gal_per_mwh": 200.0,
}
_PUE_WUE_PARAMS = {"demand_profile_mw": 1.0, "system_capacity_mw": 1.0, "pue": 1.5, "wue": 0.757}


@pytest.mark.unit
@pytest.mark.parametrize(
    "model,params,electricity_per_load,water_per_load",
    [
        (DataCenterPerformanceModel, _SIMPLE_PARAMS, 1.5, 200.0),
        (DataCenterPUEWUEPerformanceModel, _PUE_WUE_PARAMS, 1.5, 200.0),
    ],
)
def test_data_center_limited_by_feedstocks(
    model, params, electricity_per_load, water_per_load, subtests
):
    """The compute load and both consumptions follow the scarcest feedstock."""
    prob = om.Problem()
    prob.model.add_subsystem(
        "dc",
        model(
            plant_config=_pue_wue_plant_config(n_timesteps=4),
            tech_config={"model_inputs": {"performance_parameters": params}},
        ),
        promotes=["*"],
    )
    prob.setup()

    # Timesteps: enough of both, half the electricity, a quarter of the water, no electricity
    supply_fraction_electricity = np.array([2.0, 0.5, 2.0, 0.0])
    supply_fraction_water = np.array([2.0, 2.0, 0.25, 2.0])
    served = np.array([1.0, 0.5, 0.25, 0.0])
    prob.set_val("electricity_in", supply_fraction_electricity * electricity_per_load, units="MW")
    prob.set_val("water_in", supply_fraction_water * water_per_load, units="galUS/h")
    prob.run_model()

    with subtests.test("compute load"):
        assert prob.get_val("compute_load_out", units="MW") == pytest.approx(served)

    with subtests.test("consumption follows the served load"):
        electricity = prob.get_val("electricity_consumed", units="MW")
        water = prob.get_val("water_consumed", units="galUS/h")
        assert electricity == pytest.approx(served * electricity_per_load)
        assert water == pytest.approx(served * water_per_load)

    with subtests.test("demand and unmet demand"):
        assert prob.get_val("electricity_demand", units="MW") == pytest.approx(
            np.full(4, electricity_per_load)
        )
        assert prob.get_val("unmet_electricity_demand", units="MW") == pytest.approx(
            np.array([0.0, 0.5, 0.0, 1.0]) * electricity_per_load
        )
        assert prob.get_val("unmet_water_demand", units="galUS/h") == pytest.approx(
            np.array([0.0, 0.0, 0.75, 0.0]) * water_per_load
        )


@pytest.mark.unit
class TestDataCenterPUEWUEPerformance:
    def test_facility_power_and_water(self):
        """Facility power scales with PUE and water demand scales with WUE."""
        plant_config = _pue_wue_plant_config()
        prob = _build_pue_wue_perf(plant_config, _pue_wue_perf_config())
        prob.run_model()

        # 1 MW IT * PUE 1.4 = 1.4 MW total facility power
        assert prob.get_val("electricity_consumed", units="MW") == pytest.approx(np.full(24, 1.4))
        assert prob.get_val("compute_load_out", units="MW") == pytest.approx(np.full(24, 1.0))

        # 1 MW IT * 1 h = 1000 kWh * 1.0 L/kWh = 1000 L/h = 264.2 galUS/h
        water_demand = 1000.0 / 3.785
        assert prob.get_val("water_consumed", units="galUS/h") == pytest.approx(
            np.full(24, water_demand)
        )


@pytest.mark.unit
class TestDataCenterPUEWUECost:
    def test_capex_and_opex(self):
        prob = om.Problem()
        prob.model.add_subsystem(
            "dc_cost",
            DataCenterPUEWUECostModel(
                plant_config=_pue_wue_plant_config(), tech_config=_pue_wue_cost_config()
            ),
            promotes=["*"],
        )
        prob.setup()
        prob.run_model()

        # capex = 10e6 $/MW * 1 MW; fixed_om = 100e3 $/MW/year * 1 MW
        assert prob.get_val("CapEx", units="USD")[0] == pytest.approx(10_000_000.0)
        assert prob.get_val("OpEx", units="USD/year")[0] == pytest.approx(100_000.0)
