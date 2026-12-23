from attrs import field, define, validators

from h2integrate.core.utilities import merge_shared_inputs
from h2integrate.core.supported_models import register
from h2integrate.converters.data_center.data_center_baseclass import (
    DataCenterPerformanceBaseClass,
    DataCenterPerformanceBaseConfig,
)


@define(kw_only=True)
class DataCenterPerformanceModelConfig(DataCenterPerformanceBaseConfig):
    """
    Configuration class for the DataCenterPerformanceModel.

    See :class:`~h2integrate.converters.data_center.data_center_baseclass.DataCenterPerformanceBaseConfig`
    for the inherited ``system_capacity_mw`` and ``demand_profile_mw`` attributes.

    Attributes:
        compute_electrical_efficiency (float): Efficiency of converting electricity to
            compute load (0 < efficiency <= 1).
        cooling_load_ratio (float): Ratio of cooling load to electrical compute load.
        water_use_gal_per_mwh (float): Water usage per compute load in galUS/(MW*h).
    """  # noqa: E501

    compute_electrical_efficiency: float = field(validator=(validators.gt(0), validators.le(1)))
    cooling_load_ratio: float = field(validator=validators.ge(0))
    water_use_gal_per_mwh: float = field(validator=validators.ge(0))


@register
class DataCenterPerformanceModel(DataCenterPerformanceBaseClass):
    """
    Performance model for data centers.

    The total electricity demand is the compute load scaled by an electrical efficiency, plus a
    cooling load proportional to the electrical compute load. Water demand is proportional to the
    compute load. The compute load served is limited by the available electricity and water.

    Inputs:
        compute_load_demand (float array): Compute load demand profile in MW.
        system_capacity (float): Maximum compute capacity of the data center in MW.
        electricity_in (float array): Electricity input profile in MW.
        water_in (float array): Water input profile in galUS/h.

    Outputs:
        compute_load_out (float array): Compute load served in MW.
        electricity_demand (float array): Electricity needed to meet the demand in MW.
        electricity_consumed (float array): Electricity consumed in MW.
        unmet_electricity_demand (float array): Electricity demand not met by the supply in MW.
        water_demand (float array): Water needed to meet the demand in galUS/h.
        water_consumed (float array): Water consumed in galUS/h.
        unmet_water_demand (float array): Water demand not met by the supply in galUS/h.
    """

    def setup(self):
        self.config = DataCenterPerformanceModelConfig.from_dict(
            merge_shared_inputs(self.options["tech_config"]["model_inputs"], "performance"),
            additional_cls_name=self.__class__.__name__,
        )
        super().setup()

    def compute(self, inputs, outputs, discrete_inputs=None, discrete_outputs=None):
        """Compute the served compute load and the electricity and water it consumes."""
        electricity_per_load = (
            1 + self.config.cooling_load_ratio
        ) / self.config.compute_electrical_efficiency

        self.compute_feedstock_limited_load(
            inputs, outputs, electricity_per_load, self.config.water_use_gal_per_mwh
        )
