from attrs import define

from h2integrate.core.utilities import merge_shared_inputs
from h2integrate.core.supported_models import register
from h2integrate.converters.data_center.data_center_baseclass import (
    DataCenterCostBaseClass,
    DataCenterCostBaseConfig,
)


@define(kw_only=True)
class DataCenterPUEWUECostModelConfig(DataCenterCostBaseConfig):
    """
    Configuration class for the DataCenterPUEWUECostModel.

    See :class:`~h2integrate.converters.data_center.data_center_baseclass.DataCenterCostBaseConfig`
    for the inherited capacity, CapEx, and fixed OpEx attributes.
    """


@register
class DataCenterPUEWUECostModel(DataCenterCostBaseClass):
    """
    Cost model for data centers using PUE and WUE metrics.

    Cost components:

    1. CapEx: ``capex_per_mw`` * ``system_capacity_mw``
    2. Fixed OpEx: ``fixed_opex_per_mw_per_year`` * ``system_capacity_mw``

    Electricity and water costs come from the technologies that supply them.
    """

    def setup(self):
        self.config = DataCenterPUEWUECostModelConfig.from_dict(
            merge_shared_inputs(self.options["tech_config"]["model_inputs"], "cost"),
            additional_cls_name=self.__class__.__name__,
        )
        super().setup()
