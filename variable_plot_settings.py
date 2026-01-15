import cmocean.cm as ocm

class VariablePlotSettings:
    def __init__(self, variable_name_dataset, description, symbol, unit, colormap):
        self.var_name_ds = variable_name_dataset

        self.desc = description
        self.Desc = self.capitalize_first(description)
        self.symbol = symbol
        self.unit = unit

        self.colormap = colormap

    def get_label(self):
        if self.symbol == '':
            label = f"{self.Desc} $\\mathrm{{[{self.unit}]}}$"
        else:
            label = f"{self.Desc} ${self.symbol} \\mathrm{{[{self.unit}]}}$"
        return label
    
    def get_symbol(self):
        return f'${self.symbol}$'
    
    def capitalize_first(self, s):
        if not s:
            return s
        return s[0].upper() + s[1:]


plot_settings_variables = {
    'T': VariablePlotSettings(
        variable_name_dataset='votemper',
        description='conservative temperature',
        symbol='\\Theta',
        unit='K',
        colormap=ocm.thermal),
    'S': VariablePlotSettings(
        variable_name_dataset='S',
        description='salinity',
        symbol='S',
        unit='g/kg',
        colormap=ocm.haline),
    # 'aa': VariablePlotSettings(
    #     variable_name_dataset='algae_amount',
    #     description='algae amount',
    #     symbol='', # CHECK!
    #     unit='',
    #     colormap=ocm.algae),
    "dudx_linear": VariablePlotSettings(
        variable_name_dataset='dudx',
        description='',
        symbol='\\frac{\\partial u}{\\partial x}',
        unit='s^{-1}',
        colormap=ocm.delta),
    "dvdx_linear": VariablePlotSettings(
        variable_name_dataset='dvdx',
        description='',
        symbol='\\frac{\\partial v}{\\partial x}',
        unit='s^{-1}',
        colormap=ocm.delta),
    "dudy_linear": VariablePlotSettings(
        variable_name_dataset='dudy',
        description='',
        symbol='\\frac{\\partial u}{\\partial y}',
        unit='s^{-1}',
        colormap=ocm.delta),
    "dvdy_linear": VariablePlotSettings(
        variable_name_dataset='dvdy',
        description='',
        symbol='\\frac{\\partial v}{\\partial y}',
        unit='s^{-1}',
        colormap=ocm.delta),
    "ow_c": VariablePlotSettings(
        variable_name_dataset='ow_c',
        description='Okubo-Weiss parameter',
        symbol='W',
        unit='s^{-2}',
        colormap=ocm.balance),
    "ow_i": VariablePlotSettings(
        variable_name_dataset='ow_i',
        description='Okubo-Weiss parameter',
        symbol='W',
        unit='s^{-2}',
        colormap=ocm.balance),
    "vort": VariablePlotSettings(
        variable_name_dataset='vort',
        description='relative vorticity',
        symbol='\\omega',
        unit='s^{-1}',
        colormap=ocm.curl),
    "phy": VariablePlotSettings(
        variable_name_dataset='phy',
        description='phytoplankton concentration',
        symbol='',
        unit='mmol \\ m^{-3}',
        colormap=ocm.algae
    ),
    "chl": VariablePlotSettings(
        variable_name_dataset='chl',
        description='chlorophyll concentration',
        symbol='',
        unit='mg \\ m^{-3}',
        colormap=ocm.algae
    ),
    "no3": VariablePlotSettings(
        variable_name_dataset='no3',
        description='Nitrate concentration',
        symbol='Z_{NO_3}',
        unit='mmol \\ m^{-3}', # CHECK!
        colormap=ocm.matter
    )
    }

#print(plot_settings_variables['T'].get_label())  # Example usage