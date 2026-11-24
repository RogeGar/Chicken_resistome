# -*- coding: utf-8 -*-
"""

@author:
jesus.rogelio_garcia.aguirre@kcl.ac.uk

The functions in this script were taken from:
in https://github.com/clinte14/GeneCoOccurrence

An example of a paper that used the methods in that package is:
https://doi.org/10.1038/s41564-022-01162-4

I had to recreate the functions since the package was developed
for linux/mac, and I cannot set the necessary paths to use it on 
a windows machine given I don't have admin rights. So, I instead
took the functions that are needed for the analysis to perform
on the chicken resistome. I also used this as an oportunity to 
add a couple of mechanisms to improve the reliability of the results
given the characteristics of the analysed data... 
"""

import os
import numpy as np
import pandas as pd
import math as math

## Again, the following code was taken from:
## https://github.com/clinte14/GeneCoOccurrence
## all credit goes to the authors of that repository.
## I just changed a couple of things to make the functions
## compatible with my pipeline

########################################################################################################################
#this function calculates all the terms needed for pearson correlation
#FUNCTION: calc_pearson_terms(pa_df, gene_names), returns E_i (dict gene:# species containing gene) N is total # of species
#Cij_df contains number of species containing both genes i and j
def calc_pearson_terms(pa_df, gene_names, 
                       out_directory=None, verbose=False):
    """

    Parameters
    ----------
    pa_df : pandas.DataFrame
        Data frame with the presence/absence of genes,
        with N samples as rows, and G genes as columns. 
    gene_names : list
        List with the name of the genes to consider in the analysis.
    out_directory : str, optional
        Directory to save the output dataframes as csv files. 
        The default is None.
    verbose : bool, optional
        Whether you want to receive info on the progress of the script. 
        The default is False.

    Returns
    -------
    E_g : pandas.Series
        Series with the number of total samples with the presence of each gene.
        The index are the genes to consider in the analysis.
    Cij_df : pandas.DataFrame
        DataFrame counting the samples with the presence of each pair of genes
        simultaneously.
    N : int
        Total number of samples in the dataset.

    """
    if verbose:
        print("Computing co-ocurrence counts, this takes about 30s...\n")
    E_g = pa_df.sum(axis=0)

    N = len(pa_df)
    
    Cij_df = pd.DataFrame([], index=gene_names, columns=gene_names)
    for i in range(len(gene_names)):
        g1 = gene_names[i]
        for j in range(1+gene_names.index(g1),len(gene_names)):
            g2 = gene_names[j]
            Cij_df.loc[g1,g2] = sum((pa_df[g1]==1) & (pa_df[g2]==1))    
    Cij_df = Cij_df.fillna(0)

    Cij_df = Cij_df + Cij_df.T + np.diag(E_g)

    if not out_directory is None:
        # save Cij_df to the out_directory as a csv file
        dir_dumi = os.path.join(out_directory,'GeneCoOcurrance_outputs')
        cij_dir=os.path.join(dir_dumi,'gene_co-occurrence_count.csv')
        
        Cij_df.to_csv(cij_dir)
        if verbose:
            print(f"The gene co-occurrence count (Cij_df) was saved at:\n '{cij_dir}\n")  
    
    return E_g, Cij_df, N

def phi_coefficient(E_g, Cij_df, N, gene_names):
    """
    computes the phi coefficient as 
    phi_coeficient_ij = ______(̲N̲*̲C̲i̲j̲ ̲-̲ ̲E̲i̲*̲E̲j̲)̲______
                         sqrt(Ei*Ej*(N-Ei)*(N-Ej))
    with
        N: Total samples
        Ei: Total occurrances of i-th gene
        Ej: Total occurrances of j-th gene
        Cij: Total co-occurrances of i-th and j-th genes
    
        Parameters
    ----------
    E_g : pandas.Series
        Series with the number of total samples with the presence of each gene.
        The index are the genes to consider in the analysis.
    Cij_df : pandas.DataFrame
        DataFrame counting the samples with the presence of each pair of genes
        simultaneously.
    N : int
        Total number of samples in the dataset.

    Returns
    -------
    phi : pandas.DataFrame
        phi-correlation score for each pair of samples.
    phi_inv : pandas.DataFrame
        Inverse (or pseudo-inverse when rank(phy)<|genes|) of phi.
    """

    NCij = N*Cij_df.values
    EiEj = np.outer(E_g.values,E_g.values.T)
    N_Ei = N - np.tile(E_g.values[:, None], (1, len(E_g)))
    N_Ej = N - np.tile(E_g.values[:, None], (1, len(E_g))).T

    phi = (NCij - EiEj) / np.sqrt(EiEj*N_Ei*N_Ej)
    phi_df = pd.DataFrame(phi,index=gene_names,columns=gene_names, dtype=float)

    ## calculate the inverse/pseudoinverse
    rank = np.linalg.matrix_rank(phi)
    if rank < len(phi):
        print("***Warning***")
        print(f"The correlation matrix has {len(phi)} variables, and {rank} rank...")
        print("so, it is a singular matrix and the pseudoinverse will be computed for the partial correlation analysis")
        print("linear dependency might caused mathematical inestability in the computed scores...")

    phi_inv = np.linalg.pinv(phi)

    phi_inv_df = pd.DataFrame(phi_inv,index=gene_names,columns=gene_names, dtype=float)

    return phi_df, phi_inv_df


