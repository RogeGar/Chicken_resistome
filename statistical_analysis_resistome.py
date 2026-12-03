# -*- coding: utf-8 -*-
"""

@author:
jesus.rogelio_garcia.aguirre@kcl.ac.uk

V0.2

This is intended to be the main script to perform the following task:

    Determine whether the chicken gut resistome is organised into groups of 
    resistance genes and/or mobile resistant genes that change together over 
    the production cycle (resistance modules), rather than as individual genes 
    as analysed in the published studies. Model how these modules change 
    within each farm from t1 to t3, and test whether the temperature and 
    humidity conditions in the period before each sampling, and antibiotic 
    use, explain these changes. Then determine whether the same modules are 
    found in the genomes of E. coli isolates from the same farms and time 
    points, including on mobile genetic elements, and whether carrying them 
    explains the isolates’ resistance phenotypes after accounting for the 
    population structure of the isolates.
    
The script is a work in progress...
"""
import utils
import GeneCoOcurrence
import pandas as pd
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from scipy.stats import chi2_contingency, MonteCarloMethod
import analyses


##********************************************************
##*******************Directories**************************
##********************************************************
## set directories and file names
repo_dir = os.getcwd()
ARGs_presence_file = "data/MGS_ARGs_NatFood2023.xlsx"
sup_tabs_FoodPaper_file = "data/Supplementary_tables_FoodPaper.xlsx"
outputs_dir = os.path.join(repo_dir,"outputs/")

#*********************************************************
##**********************Seeds*****************************
##********************************************************
random_seed = 11
random_generator_np = np.random.default_rng(seed=random_seed)


#*********************************************************
##******************Main analysis*************************
##********************************************************
if __name__ == "__main__":
    ## load data and clean files
    metadata = pd.read_excel(os.path.join(repo_dir,sup_tabs_FoodPaper_file), 
                            index_col=0, sheet_name = "samples_metadata")

    ARGs_presence = pd.read_excel(os.path.join(repo_dir,ARGs_presence_file),
                                index_col=0, sheet_name="ARGBinary")
    ARGs_presence = ARGs_presence.drop(labels="(blank)",axis=0)
    ARGs_presence = ARGs_presence.drop(labels="(blank)",axis=1)
    new_idx = [idx[:-3] for idx in ARGs_presence.index]
    ##__________________________________________________________________________________________________________________________
    ##__________________________________________________________________________________________________________________________
    ## check that the samples are in the metadata file too
    ## remove the samples with no metadata available
    counter = 0
    missing_samples = []
    for idx in new_idx:
        if idx in metadata.index:
            counter += 1
        else:
            missing_samples.append(idx)
    print(f"{(100*counter/len(new_idx)):,.2f} % of samples in the ARGs table were found in the metadata...\n")

    ARGs_presence.index = new_idx

    if len(new_idx) != counter:
        print(f"{len(new_idx) - counter} samples were missing:")
        [print(ms) for ms in missing_samples]

        [new_idx.remove(idx) for idx in missing_samples]

    instances = new_idx
    del new_idx
    ##__________________________________________________________________________________________________________________________
    ##__________________________________________________________________________________________________________________________
    ## identify and store important info
    ARGs = ARGs_presence.columns
    t_points = sorted([t for t in metadata["Timepoint"].unique()])
    locations = list(np.unique(metadata["Sample Collection Place"]))
    samples_with_cultive = list(metadata[metadata["Cultured E.coli"]=="Yes"].index)
    ##__________________________________________________________________________________________________________________________
    ##__________________________________________________________________________________________________________________________
    ## check rare occurrances prior to pruning by other criteria
    print("Analysing prevalence in general...")
    prevalence_general = ARGs_presence.mean(axis=0)

    rare_treshold = 0.01 # present in less than 1% of samples
    rare_ARGs = list(ARGs[prevalence_general < rare_treshold])

    ## checking the distribution of AMR per antibiotic
    antib_R_S_dist = pd.read_excel(os.path.join(repo_dir,sup_tabs_FoodPaper_file), 
                                index_col=0, sheet_name = "Antibiotics_res-sus_distibution") 
    
    antib_R_S_dist["Res prevalence"] = antib_R_S_dist["Number of resistant isolates"] / (antib_R_S_dist["Number of resistant isolates"]+antib_R_S_dist["Number of susceptible isolates"])
    rare_resistance = list(antib_R_S_dist["Abbreviation"][antib_R_S_dist["Res prevalence"]<rare_treshold].values)
    dumi_rare_occurrances = []
    if len(rare_resistance)>0:
        for antib in rare_resistance:
            resistant_samples = list(metadata[metadata[antib] == "R"].index)

            matching_rare_ARGs = np.array(rare_ARGs)[(ARGs_presence.loc[resistant_samples,rare_ARGs].sum(axis=0)>0).values].tolist()

            for ARG in matching_rare_ARGs:
                comb = ARG + "/" + antib
                tot_samps_ARG = ARGs_presence[ARG].sum()
                tot_samps_res = int(antib_R_S_dist[antib_R_S_dist["Abbreviation"]==antib]["Number of resistant isolates"].values[0])
                co_ocurrances = ARGs_presence.loc[resistant_samples,ARG].sum()
                dumi_rare_occurrances.append([comb,tot_samps_ARG,tot_samps_res,co_ocurrances])

                
    rare_ocurrances = pd.DataFrame(dumi_rare_occurrances,columns=["Combination","Tot. samples with the ARG", "Tot. samples Res. to the antibiotic", "Ocurrances together"])

    rare_ocurrances.to_csv(os.path.join(outputs_dir,"co-ocurrances of low count ARGs and resistance phenotypes.csv"))
    print("A csv file summarising the co-ocurrance of extremelly low count ARGs with rare resistant phenotypes has been saved at:")
    print(os.path.join(outputs_dir,"co-ocurrances of low count ARGs and resistance phenotypes.csv"))
    ##__________________________________________________________________________________________________________________________
    ##__________________________________________________________________________________________________________________________
    ## create a data_masterfile, it will be helpful to get the metrics
    ## per group using the .crosstab and .groupby methods of pandas DataFrames
    data_master = ARGs_presence.loc[instances].copy()
    print("The samples with no metadata available have been removed for further analyses.\n")
    data_master["Timepoint"] = metadata.loc[instances,"Timepoint"]
    data_master["Sample Collection Place"] = metadata.loc[instances,"Sample Collection Place"]
    data_master["Total length"] = metadata.loc[instances,"Total length"]

    locations_general = [loc.split(" ")[0] for loc in data_master["Sample Collection Place"].values]
    data_master["Region"] = locations_general
    samples_per_loc_and_time = pd.crosstab(data_master["Sample Collection Place"], 
                                           data_master["Timepoint"])

    bad_locations = list(samples_per_loc_and_time[(samples_per_loc_and_time == 0).any(axis=1)].index)
    print("The following locations have no samples at some time point:")
    [print(loc) for loc in bad_locations]
    print("Hence, samples from there will be removed for further analyses...")

    dumi_bad_locations = [loc in bad_locations for loc in data_master["Sample Collection Place"]] 
    samples_in_bad_locations = data_master.index[dumi_bad_locations]
    ## check that the numbers match
    assert len(samples_in_bad_locations)==samples_per_loc_and_time.loc[bad_locations].sum().sum(), "The total samples in the identified bad locations doesn't match the number of sample IDs identified... check for potential errors\n"

    data_master_all = data_master.copy()
    
    ## prune farms with no samples at any given time point
    [instances.remove(bad_sample) for bad_sample in samples_in_bad_locations]

    ## check that the number of samples match
    assert len(ARGs_presence) == (len(instances)+len(samples_in_bad_locations)+len(missing_samples)), "The number of original samples doesn't match the current number of samples plus the pruned ones... check for errors\n"

    data_master = data_master.loc[instances]
    print(f"{len(samples_in_bad_locations)} samples have been removed from the dataset for the above reason.\n")
    ##__________________________________________________________________________________________________________________________
    ##__________________________________________________________________________________________________________________________
    ## analyse whether there are ARGs only present at specific locations
    
    ## look for ARGs that ended up with zero occurrances after the sample pruning
    #ARGs_zero_occurrances = data_master.T.loc[ARGs][data_master.T.loc[ARGs].sum(axis=1)==0].index
    print("Identifying genes with zero ocurrances after cleaning samples by the above criteria...")
    ARGs_zero_occurrances = analyses.genes_conditioned_category_presence(data_master, "Timepoint",ARGs,"==0").index
    ##create a new list of ARGs that are present in the current cohort
    print(f"The displayed {len(ARGs_zero_occurrances)} genes will be removed from further analyses...")
    [print(g) for g in list(ARGs_zero_occurrances)]
    ARGs_pruned = list(ARGs)
    [ARGs_pruned.remove(ARG) for ARG in ARGs_zero_occurrances]

    ## look for genes that appear only at one given 
    ## category by timepoint, sample location, and region
    genes_one_category = {}
    categories = ["Timepoint",
                  "Sample Collection Place",
                  "Region"]
    genes_all_categories = {}
    for category in categories:
        dumi_save_dir = os.path.join(outputs_dir,category)
        dumi_tittle = "genes_present_at_only_one_category"    
        ARGs_condition_df = analyses.genes_conditioned_category_presence(data_master, 
                                   category, 
                                   ARGs_pruned,
                                   "==1",
                                   dumi_save_dir,
                                   dumi_tittle,
                                   plot = True)
        genes_one_category.update({category : ARGs_condition_df})
        del ARGs_condition_df, dumi_save_dir
    ##__________________________________________________________________________________________________________________________
    ##__________________________________________________________________________________________________________________________
    ## now look for genes that are present across all the 
    ## categories by timepoint, sample location, and region
    ## and perform the fuzzy clustering of genes using their prevalence
    ## at different levels.
    print("The data will be analysed at 'Timepoint', ''Sample Collection Place'', and 'Region' level.")
    print("The presence, prevalence, and fuzzy clustering by the categories in these levels will be perform")
    print("and  the results on these analyses will be saved in folders for each level at:")
    print(outputs_dir,"\n")
    print("The fuzzy analysis will use the arbitrary treshold of 0.8 for 'hard clustering' for the figures")
    
    for category in categories:
        dumi_save_dir = os.path.join(outputs_dir,category)
        dumi_tittle = "genes_present_at_all_categories"   
        ## this part looks for genes that are present in all the categories
        ## at each analysed level 
        ARGs_condition_df = analyses.genes_conditioned_category_presence(data_master, 
                                    category, 
                                    ARGs_pruned,
                                    f"=={len(np.unique(data_master[category]))}",
                                    dumi_save_dir,
                                    dumi_tittle)
        genes_all_categories.update({category : ARGs_condition_df})

        ## analyse prevalence and fuzzy clustering
        membership_treshold = 0.8
        fuzzy_clustering_results = analyses.analyse_prevalence(data_master, category, 
                                                            ARGs_pruned, fuzzy_clustering = True,
                                                            fuzzy_metrics = ["MPC","PE","XBI","FS"],
                                                            random_seed = random_seed, save = dumi_save_dir, 
                                                            tittle = f"prevalence_by_{category}",
                                                            membership_treshold = membership_treshold)
        
        

        del ARGs_condition_df, dumi_save_dir

    ##__________________________________________________________________________________________________________________________
    ##__________________________________________________________________________________________________________________________
    ## now look for genes that are present across all the 
    ## categories by timepoint, sample location, and region
    











    
    # ## identify the ARGs that are only present at one
    # ## collection site
    # analyses.genes_conditioned_category_presence(data_master, 
    #                                             "Sample Collection Place", 
    #                                             ARGs_pruned,
    #                                             "==1",
    #                                             save = None)

    # ## identify the ARGs that are only present at one
    # ## region
    # analyses.genes_conditioned_category_presence(data_master, 
    #                                             "Region", 
    #                                             ARGs_pruned,
    #                                             "==1",
    #                                             save = None)

    # location_presence = (data_master.groupby(
    #         "Sample Collection Place", 
    #         observed=False)[ARGs_pruned].max())
    
    # ARGs_one_location = np.array(ARGs_pruned)[location_presence.sum() == 1].tolist()
    # ARGs_one_location_df = location_presence[ARGs_one_location].T.sort_values(list(np.unique(data_master["Sample Collection Place"])), ascending=False)
    # utils.plot_presence_absence_table(ARGs_one_location_df)

    # region_presence = (data_master.groupby(
    #             "Region", 
    #             observed=False)[ARGs_pruned].max())
    # ARGs_one_region = np.array(ARGs_pruned)[region_presence.sum() == 1].tolist()
    # ARGs_one_region_df = region_presence[ARGs_one_region].T.sort_values(list(np.unique(data_master["Region"])), ascending=False)
    # utils.plot_presence_absence_table(ARGs_one_region_df)


    # prev_per_time = data_master.groupby("Timepoint")[ARGs].mean()
    # prev_per_loc = data_master.groupby("Sample Collection Place")[ARGs].mean()





    

    # ## I am renaming this from prevalence to relative_gene_frequency
    # ## since the name is missleading
    # relative_gene_frequency_by_time = ocurrances.copy()
    # relative_gene_frequency_by_gene = ocurrances.copy()
    # for t in t_points:
    #     relative_gene_frequency_by_time[t] = relative_gene_frequency_by_time[t] / relative_gene_frequency_by_time[t].values.sum()
    # for g in ARGs:
    #     relative_gene_frequency_by_gene.loc[g] = relative_gene_frequency_by_gene.loc[g] / relative_gene_frequency_by_gene.loc[g].values.sum()

    # ## computing actual prevalence
    
    # prevalence_by_time = ocurrances.copy()
    # prevalence_by_gene = ocurrances.copy()
    # for t in t_points:
    #     prevalence_by_time[t] = prevalence_by_time[t] / len(idx_per_t[t])
    # for g in ARGs:
    #     prevalence_by_gene.loc[g] = prevalence_by_gene.loc[g] / prevalence_by_gene.loc[g].values.sum()

    
    # analyses.fuzzy_clustering_analysis(prevalence_by_time, ARGs, t_points,
    #                           fuzzy_metrics = ["MPC","PE","XBI","FS"],
    #                           random_seed = 11)

    

    # ## plot the trajectories using the standardised data
    # title = "Longitudinal gene trajectories by fuzzy membership (standardised data)"
    # y_label = "Standardised prevalence"
    # utils.plot_by_fuzzy_cluster(t_points=t_points, data=prevalence_by_time_std.values, 
    #                             c=c, membership_treshold=membership_treshold, u=u, cntr=cntr,
    #                             title=title, y_label = y_label, plot_centroids = True,
    #                             save=outputs_dir)

    # ## plot the trajectories using the normalised data
    # title = "Longitudinal gene trajectories by fuzzy membership (normalised data)"
    # y_label = "Normalised prevalence"
    # ## standardise accross time points (so, per gene)
    # dumi_norm = np.apply_along_axis(utils.norm, 0, prevalence_by_time)
    # prevalence_by_time_norm = pd.DataFrame(dumi_norm,index=ARGs,columns=t_points)
    # del dumi_norm
    # utils.plot_by_fuzzy_cluster(t_points, prevalence_by_time_norm.values, 
    #                             c, membership_treshold, 
    #                             u, cntr, title=title, y_label=y_label,
    #                             save=outputs_dir)



    ##*************************************************
    ## testing for significance in longitudinal changes
    ##*************************************************
    # print("Running statistical (chi-squared) analyses.\n This step takes a few minutes.")
    # change_statistic_and_P = pd.DataFrame([],columns=["statistic","P-value"],index=ARGs)
    # for g in ARGs:
    #     ## contingency table for the gene
    #     dumi = np.zeros((2,len(t_points))) # first row gene present, second absent
    #     dumi[0,:] = ocurrances.loc[g].values
    #     dumi[1,:] = len(instances) - ocurrances.loc[g].values
    #     res = chi2_contingency(dumi, 
    #                         correction=False,
    #                         method=MonteCarloMethod(n_resamples=int(10e5), 
    #                                                 rng=random_generator_np))
    #     change_statistic_and_P.loc[g,"statistic"] = res.statistic 
    #     change_statistic_and_P.loc[g,"P-value"] = res.pvalue

    # dumi_results = pd.DataFrame([], index=ARGs,
    #                             columns=["hard_fuzzy_cluster","membership_score","chi-sqrt_P-v"])
    # hard_fuzzy_clusters = u.argmax(axis=0)
    # membership_scores = u.max(axis=0)

    # dumi_results["hard_fuzzy_cluster"] = hard_fuzzy_clusters
    # dumi_results["membership_score"] = membership_scores
    # dumi_results["chi-sqrt_P-v"] = change_statistic_and_P["P-value"]
    # dumi_results.to_csv(os.path.join(outputs_dir,"preliminary_results.csv"))










