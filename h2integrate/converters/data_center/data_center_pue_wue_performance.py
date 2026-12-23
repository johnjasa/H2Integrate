import csv
from typing import ClassVar
from pathlib import Path

import numpy as np
import eeweather
from attrs import field, define, converters, validators

from h2integrate.core.utilities import merge_shared_inputs
from h2integrate.core.supported_models import register
from h2integrate.converters.data_center.data_center_baseclass import (
    DataCenterPerformanceBaseClass,
    DataCenterPerformanceBaseConfig,
)


LITERS_PER_GALLON = 3.785


@define(kw_only=True)
class DataCenterPUEWUEPerformanceModelConfig(DataCenterPerformanceBaseConfig):
    """
    Configuration class for the DataCenterPUEWUEPerformanceModel.

    This model uses Power Usage Effectiveness (PUE) and Water Usage Effectiveness (WUE)
    to determine the total power and water consumption from a given compute IT workload. The
    lookup values are from [1] and [2].

    [1] Lei, Nuoa, and Eric Masanet. "Climate- and technology-specific PUE and WUE estimations
    for US data centers using a hybrid statistical and thermodynamics-based approach."
    Resources, Conservation and Recycling 182 (2022): 106323.

    [2] Lei, N., Lu, J., Shehabi, A., and Masanet, E. "The water use of data center workloads:
    A review and assessment of key determinants." Resources, Conservation and Recycling 219
    (2025): 108310.

    See :class:`~h2integrate.converters.data_center.data_center_baseclass.DataCenterPerformanceBaseConfig`
    for the inherited ``system_capacity_mw`` and ``demand_profile_mw`` attributes.

    Attributes:
        pue (float, optional): Power Usage Effectiveness ratio (total facility power / IT
            equipment power), greater than 1. A PUE of 1.5 means 1.5 kW of total facility power
            per 1 kW of IT equipment power. Must be provided together with ``wue``. Defaults to
            None, which means PUE is looked up by climate zone.
        wue (float, optional): Water Usage Effectiveness in liters per kWh of IT equipment
            energy, greater than or equal to 0. Must be provided together with ``pue``. Defaults
            to None, which means WUE is looked up by climate zone.
        climate_zone (str, optional): IECC climate zone. One of "1A", "2A", "2B", "3A", "3B",
            "3C", "4A", "4B", "4C", "5A", "5B", "6A", "6B", "7", or "8". Cannot be combined with
            ``pue`` and ``wue``. If all three are None, the climate zone is determined from the
            ``latitude`` and ``longitude`` inputs. Defaults to None.
        efficiency_level (str, optional): "efficient" (5th percentile PUE/WUE values) or
            "inefficient" (95th percentile values). Defaults to "efficient".
        cooling_configuration (int, optional): Cooling configuration case, an integer from 1
            to 12 (see ``COOLING_CONFIGURATIONS``). Defaults to None, which selects the
            configuration automatically.
        optimize_for (str, optional): Metric minimized when the cooling configuration is
            selected automatically, either "pue" or "wue". Defaults to "pue".
        size_sqft (float, optional): Floor area of the data center in square feet, greater than
            0. Limits the automatic selection of the cooling configuration. Defaults to None.
    """  # noqa: E501

    # Mapping of cooling configuration integer to description
    COOLING_CONFIGURATIONS: ClassVar[dict[int, str]] = {
        1: "Large-scale DC; Airside economizer + adiabatic cooling + (water-cooled chiller)",
        2: "Large-scale DC; Waterside economizer + (water-cooled chiller)",
        3: "Midsize DC; Airside economizer + (water-cooled chiller)",
        4: "Midsize DC; Waterside economizer + (water-cooled chiller)",
        5: "Midsize DC; Water-cooled chiller",
        6: "Midsize DC; Airside economizer + (air-cooled chiller)",
        7: "Midsize DC; Air-cooled chiller",
        8: "Small DC; Water-cooled chiller",
        9: "Small DC; Air-cooled chiller",
        10: "Small DC; Direct expansion system",
        # Direct-to-chip liquid cooling variants. "Air-cooled" here refers to the
        # heat-reject side (dry cooler); "water-cooled" uses a water-cooled
        # chiller / cooling tower. In both cases the primary ITE loop is warm
        # water in direct contact with the chip cold plates.
        11: (
            "Liquid-cooled DC; Direct-to-chip liquid loop + dry cooling + adiabatic cooling"
            " + (air-cooled chiller)"
        ),
        12: (
            "Liquid-cooled DC; Direct-to-chip liquid loop + waterside economizer"
            " + (water-cooled chiller)"
        ),
    }

    # Cooling configuration cases valid for each data center size category.
    # Large-scale: > 20,000 sqft; Midsize: 1,000-20,000 sqft; Small: < 1,000 sqft
    # Liquid-cooled cases 11-12 are applicable to both large and midsize builds.
    SIZE_COOLING_CONFIGURATIONS: ClassVar[dict[str, list[int]]] = {
        "large": [1, 2, 11, 12],
        "midsize": [3, 4, 5, 6, 7, 11, 12],
        "small": [8, 9, 10],
    }

    # Square-footage thresholds for size classification
    LARGE_SQFT_THRESHOLD: ClassVar[int] = 20_000
    SMALL_SQFT_THRESHOLD: ClassVar[int] = 1_000

    # IECC climate zones included in the PUE/WUE dataset
    CLIMATE_ZONES: ClassVar[tuple[str, ...]] = (
        "1A",
        "2A",
        "2B",
        "3A",
        "3B",
        "3C",
        "4A",
        "4B",
        "4C",
        "5A",
        "5B",
        "6A",
        "6B",
        "7",
        "8",
    )

    pue: float | None = field(default=None, validator=validators.optional(validators.gt(1.0)))
    wue: float | None = field(default=None, validator=validators.optional(validators.ge(0)))
    climate_zone: str | None = field(
        default=None,
        converter=converters.optional(str),
        validator=validators.optional(validators.in_(CLIMATE_ZONES)),
    )
    efficiency_level: str = field(
        default="efficient", validator=validators.in_(("efficient", "inefficient"))
    )
    cooling_configuration: int | None = field(
        default=None,
        validator=validators.optional(validators.in_(tuple(COOLING_CONFIGURATIONS))),
    )
    optimize_for: str = field(default="pue", validator=validators.in_(("pue", "wue")))
    size_sqft: float | None = field(default=None, validator=validators.optional(validators.gt(0)))

    def __attrs_post_init__(self):
        # Check to see if the user has provided either PUE/WUE or climate zone (but not both).
        # It is also allowed to supply neither, in which case the climate zone is inferred
        # from the site's latitude/longitude.
        has_pue = self.pue is not None
        has_wue = self.wue is not None
        has_climate_zone = self.climate_zone is not None

        if has_pue != has_wue:
            missing = "wue" if has_pue else "pue"
            provided = "pue" if has_pue else "wue"
            raise ValueError(
                f"Both 'pue' and 'wue' must be provided together, but only '{provided}' was "
                f"supplied. Provide '{missing}' as well, or omit both and supply 'climate_zone' "
                f"instead (or omit all three to infer the climate zone from the site "
                f"latitude/longitude)."
            )

        if has_pue and has_climate_zone:
            raise ValueError("Provide either 'pue'/'wue' or 'climate_zone', not both.")


@register
class DataCenterPUEWUEPerformanceModel(DataCenterPerformanceBaseClass):
    """
    Performance model for data centers using Power Usage Effectiveness (PUE) and
    Water Usage Effectiveness (WUE).

    PUE = Total Facility Power / IT Equipment Power
    WUE = Water Used / IT Equipment Energy

    The compute IT load served is limited by the available electricity and water.

    Inputs:
        compute_load_demand (float array): Compute IT workload demand in MW.
        system_capacity (float): Maximum IT capacity in MW.
        electricity_in (float array): Available electricity in MW.
        water_in (float array): Available water in galUS/h.
        pue (float): Power Usage Effectiveness. Only present when ``pue``/``wue`` or
            ``climate_zone`` are set in the config.
        wue (float): Water Usage Effectiveness in L/(kW*h). Only present when ``pue``/``wue``
            or ``climate_zone`` are set in the config.
        latitude (float): Site latitude in degrees. Only present when ``pue``, ``wue``, and
            ``climate_zone`` are all omitted.
        longitude (float): Site longitude in degrees. Only present when ``pue``, ``wue``, and
            ``climate_zone`` are all omitted.

    Outputs:
        compute_load_out (float array): Compute IT load served in MW.
        electricity_demand (float array): Facility power needed to meet the demand in MW.
        electricity_consumed (float array): Facility power consumed in MW.
        unmet_electricity_demand (float array): Electricity demand not met by the supply in MW.
        water_demand (float array): Water needed to meet the demand in galUS/h.
        water_consumed (float array): Water consumed in galUS/h.
        unmet_water_demand (float array): Water demand not met by the supply in galUS/h.
        power_usage_effectiveness (float): PUE used in the calculation.
        water_usage_effectiveness (float): WUE used in the calculation in L/(kW*h).

    Discrete Outputs:
        climate_zone (str): IECC climate zone used for the lookup, None if PUE/WUE were given.
        cooling_configuration (int): Cooling configuration case used for the lookup, or the
            value from the config if PUE/WUE were given.
    """

    def setup(self):
        self.config = DataCenterPUEWUEPerformanceModelConfig.from_dict(
            merge_shared_inputs(self.options["tech_config"]["model_inputs"], "performance"),
            additional_cls_name=self.__class__.__name__,
        )
        super().setup()

        self.use_site_location = self.config.pue is None and self.config.climate_zone is None
        self._location_lookups = {}
        pue, wue = self.config.pue, self.config.wue
        cooling_configuration = self.config.cooling_configuration

        if self.use_site_location:
            # NaN defaults so that a missing site connection raises an error in compute
            self.add_input("latitude", val=np.nan, units="deg", desc="Site latitude")
            self.add_input("longitude", val=np.nan, units="deg", desc="Site longitude")
        else:
            if pue is None:
                pue, wue, cooling_configuration = self.lookup_pue_wue(self.config.climate_zone)
            self.add_input(
                "pue",
                val=pue,
                units="unitless",
                desc="Power Usage Effectiveness (total facility power / IT equipment power)",
            )
            self.add_input(
                "wue",
                val=wue,
                units="L/(kW*h)",
                desc="Water Usage Effectiveness (water per unit of IT equipment energy)",
            )

        self.add_output(
            "power_usage_effectiveness",
            val=0.0,
            units="unitless",
            desc="Power Usage Effectiveness used in the calculation",
        )
        self.add_output(
            "water_usage_effectiveness",
            val=0.0,
            units="L/(kW*h)",
            desc="Water Usage Effectiveness used in the calculation",
        )
        self.add_discrete_output(
            "climate_zone", val=self.config.climate_zone, desc="IECC climate zone"
        )
        self.add_discrete_output(
            "cooling_configuration",
            val=cooling_configuration,
            desc="Cooling configuration case",
        )

    def compute(self, inputs, outputs, discrete_inputs=None, discrete_outputs=None):
        """Compute the served IT load and the facility power and water it consumes."""
        if self.use_site_location:
            latitude = inputs["latitude"].item()
            longitude = inputs["longitude"].item()
            if np.isnan(latitude) or np.isnan(longitude):
                raise ValueError(
                    "Could not resolve PUE/WUE: neither 'pue'/'wue' nor 'climate_zone' were "
                    "supplied, and the site latitude/longitude are not connected. Add "
                    "[<site_name>, <tech_name>, latitude] and "
                    "[<site_name>, <tech_name>, longitude] to `site_to_tech_connections` in "
                    "the plant config."
                )

            # The station search is slow and compute can be called repeatedly by a solver
            if (latitude, longitude) not in self._location_lookups:
                climate_zone = self.determine_iecc_climate_zone(latitude, longitude)
                self._location_lookups[(latitude, longitude)] = (
                    climate_zone,
                    *self.lookup_pue_wue(climate_zone),
                )
            climate_zone, pue, wue, cooling_configuration = self._location_lookups[
                (latitude, longitude)
            ]
            discrete_outputs["climate_zone"] = climate_zone
            discrete_outputs["cooling_configuration"] = cooling_configuration
        else:
            pue = inputs["pue"]
            wue = inputs["wue"]

        outputs["power_usage_effectiveness"] = pue
        outputs["water_usage_effectiveness"] = wue

        # WUE in L/(kW*h) is converted to galUS/h of water per MW of IT load
        water_per_load = wue * 1000 / LITERS_PER_GALLON

        self.compute_feedstock_limited_load(inputs, outputs, pue, water_per_load)

    def lookup_pue_wue(self, climate_zone):
        """Look up PUE and WUE for a climate zone using the settings in the config."""
        return self.determine_pue_wue_by_climate_zone(
            climate_zone=climate_zone,
            efficiency=self.config.efficiency_level,
            cooling_configuration=self.config.cooling_configuration,
            optimize_for=self.config.optimize_for,
            size_sqft=self.config.size_sqft,
        )

    def determine_iecc_climate_zone(self, latitude, longitude):
        """
        Determine the IECC climate zone based on latitude and longitude.

        Uses the eeweather library to identify the nearest weather station for the given
        location and retrieves its IECC climate zone and moisture regime classification.

        Args:
            latitude (float): Latitude of the location.
            longitude (float): Longitude of the location.

        Returns:
            str: The IECC climate zone for the given location (e.g., "2A", "4B").
        """
        ranked_stations = eeweather.rank_stations(latitude, longitude)
        station, warnings = eeweather.select_station(ranked_stations)
        iecc_zone = station.iecc_climate_zone
        iecc_moisture = station.iecc_moisture_regime

        if warnings:
            raise UserWarning(
                "Warnings encountered when selecting weather station for location "
                f"({latitude}, {longitude}): {warnings}"
            )

        # IECC zones 7 and 8 do not use a moisture-regime suffix.
        return f"{iecc_zone}{iecc_moisture}" if iecc_moisture else str(iecc_zone)

    def _classify_size(self, size_sqft):
        """Return "large", "midsize", or "small" based on floor area in square feet."""
        if size_sqft > self.config.LARGE_SQFT_THRESHOLD:
            return "large"
        elif size_sqft >= self.config.SMALL_SQFT_THRESHOLD:
            return "midsize"
        else:
            return "small"

    def determine_pue_wue_by_climate_zone(
        self,
        climate_zone,
        efficiency="efficient",
        cooling_configuration=None,
        optimize_for="pue",
        size_sqft=None,
    ):
        """
        Determine typical PUE and WUE values based on IECC climate zone and efficiency level.

        Reads from a CSV data file containing PUE/WUE values keyed by climate zone, cooling
        configuration (case), and quantile. If ``cooling_configuration`` is not provided, the
        best configuration is selected automatically based on ``optimize_for`` and, optionally,
        ``size_sqft``.

        The values are from the climate- and technology-specific estimates of:

        * Lei, N., and Masanet, E. (2022). "Climate- and technology-specific PUE and WUE
          estimations for U.S. data centers using a hybrid statistical and thermodynamics-based
          approach." Resources, Conservation and Recycling, 182, 106323.
        * Lei, N., Lu, J., Shehabi, A., and Masanet, E. (2025). "The water use of data center
          workloads: A review and assessment of key determinants." Resources, Conservation and
          Recycling, 219, 108310.

        The arguments are validated by :class:`DataCenterPUEWUEPerformanceModelConfig`.

        Args:
            climate_zone (str): The IECC climate zone (e.g., "2A", "4B").
            efficiency (str): Either "efficient" (5th percentile) or "inefficient"
                (95th percentile). Defaults to "efficient".
            cooling_configuration (int | None): The cooling configuration number (1-12) to look
                up. If None, the configuration is selected automatically. Valid values::

                    1  - Large-scale DC; Airside economizer + adiabatic cooling
                         + (water-cooled chiller)
                    2  - Large-scale DC; Waterside economizer + (water-cooled chiller)
                    3  - Midsize DC; Airside economizer + (water-cooled chiller)
                    4  - Midsize DC; Waterside economizer + (water-cooled chiller)
                    5  - Midsize DC; Water-cooled chiller
                    6  - Midsize DC; Airside economizer + (air-cooled chiller)
                    7  - Midsize DC; Air-cooled chiller
                    8  - Small DC; Water-cooled chiller
                    9  - Small DC; Air-cooled chiller
                    10 - Small DC; Direct expansion system
                    11 - Liquid-cooled DC; Direct-to-chip liquid loop + dry cooler
                    12 - Liquid-cooled DC; Direct-to-chip liquid loop + water-cooled chiller

            optimize_for (str): When ``cooling_configuration`` is None, selects the
                configuration with the lowest "pue" or lowest "wue". Defaults to "pue".
            size_sqft (float | None): Floor area of the data center in square feet. When
                provided and ``cooling_configuration`` is None, only configurations valid for
                the corresponding size category are considered::

                    Large-scale (> 20,000 sqft): configurations 1, 2, 11, 12
                    Midsize     (1,000-20,000 sqft): configurations 3-7, 11, 12
                    Small       (< 1,000 sqft): configurations 8-10

        Returns:
            tuple: A tuple ``(pue, wue, case_num)`` for the given climate zone,
                cooling configuration, and efficiency level. ``case_num`` is the
                integer cooling-configuration case that was used (either the one
                passed in, or the one selected automatically).
        """
        quantile = {"efficient": "5th", "inefficient": "95th"}[efficiency]

        data_file = Path(__file__).parent / "pue_wue_data" / "pue_wue_data.csv"

        # Load all rows matching climate_zone + quantile
        with data_file.open(newline="") as f:
            matching_rows = [
                (int(row["Case"]), float(row["PUE"]), float(row["WUE"]))
                for row in csv.DictReader(f)
                if row["Climate Zone"] == climate_zone and row["Quantile"] == quantile
            ]

        # A zone inferred from the site location may not be in the dataset
        if not matching_rows:
            raise ValueError(
                f"No PUE/WUE data found for climate zone '{climate_zone}'. Set 'climate_zone', "
                f"or supply your PUE and WUE values directly."
            )

        if cooling_configuration is not None:
            valid_cases = [cooling_configuration]
        elif size_sqft is not None:
            valid_cases = self.config.SIZE_COOLING_CONFIGURATIONS[self._classify_size(size_sqft)]
        else:
            valid_cases = self.config.COOLING_CONFIGURATIONS

        # Pick the row with the lowest PUE or lowest WUE
        sort_index = 1 if optimize_for == "pue" else 2
        best = min(
            (row for row in matching_rows if row[0] in valid_cases), key=lambda r: r[sort_index]
        )
        return (best[1], best[2], best[0])
