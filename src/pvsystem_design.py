def pv_system(m_p_s, s_p_i, NOI): # m_p_s -> modules per string, 
                                                              #  s_p_i -> strings per inverter, 
                                                              # NOI -> number of inverters
    temp_parameters = pvlib.temperature.TEMPERATURE_MODEL_PARAMETERS["sapm"]["insulated_back_glass_polymer"]

    module_list = pvlib.pvsystem.retrieve_sam("CECMod")
    inverter_list = pvlib.pvsystem.retrieve_sam("cecinverter")
    pv_module = module_list["Canadian_Solar_Inc__CS5P_200M"]
    inverter = inverter_list["Shenzhen_Growatt_New_Energy_Technology_Co___Ltd__GROWATT_40000TL3_US__480V_"]
    pv_module_dict = pv_module.to_dict()
    inverter_dict = inverter.to_dict()
    systems = []
    for i in range(NOI):
        sys_i = pvlib.pvsystem.PVSystem(module_parameters=pv_module_dict, 
                                inverter_parameters=inverter_dict, 
                                modules_per_string=m_p_s, 
                                strings_per_inverter=s_p_i, 
                                surface_tilt=30, 
                                module_type="glass_polymer", 
                                temperature_model_parameters=temp_parameters
                                )
        systems.append(sys_i)
    return(systems)


def ModelChain(total_systems, location, pv_input):
    mc_results = []
    for sys_i in total_systems:
        mc_i = pvlib.modelchain.ModelChain(system=sys_i, location=location, aoi_model="no_loss")
        mc_i.run_model(pv_input)
        mc_results.append(mc_i.results.ac)
    return(mc_results)
