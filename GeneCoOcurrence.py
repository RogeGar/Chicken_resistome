# -*- coding: utf-8 -*-
"""

@author:
jesus.rogelio_garcia.aguirre@kcl.ac.uk

The functions in this script are a reimplementation from:
https://github.com/clinte14/GeneCoOccurrence

An example of a paper that used the methods in that package is:
https://doi.org/10.1038/s41564-022-01162-4

I had to recreate the functions in the provided original repository 
since the package was developed for linux/mac, and I cannot set the 
necessary paths to use it on a windows machine given I don't have 
admin rights. So, I instead reimplemented the functions that are 
needed for the analysis on the chicken resistome. I Changed the 
original implementation to make the functions faster and cleaner, 
but the logic remains the same...

Besides some minor chenages in notation and operations,
I changed some nested for operations with vectorised operations,
added the rank check prior to the computation of the inverse, and
changed the computation of the inverse from the regular 
Moore-Penrose pseudo inverse to two approaches using truncated
eigen values and ridge regularisation. The Moore-Penrose was leading
to mathematical inestability and bias calculations. I changed to the
other two since they provide stability. But, since these two 
alternatives might add bias to the estimation of the partial correlation
I decided to use both, and then check the agreement of the partial
correlations found with both approaches. E.g. the for each gene,
are these two approaches finding the same gene as the most 
(positvely) correlated?
"""

import os
import numpy as np
import pandas as pd
import math as math

## Again, the following code is a reimplementation of:
## https://github.com/clinte14/GeneCoOccurrence
## all credit goes to the authors of that repository.

########################################################################################################################

def calc_dumi_terms(pa_df, gene_names, 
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
    E_g = pa_df[gene_names].sum(axis=0)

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
        if not os.path.isdir(out_directory):
            os.mkdir(out_directory)
        dir_dumi = os.path.join(out_directory,'GeneCoOcurrance_outputs')
        cij_dir=os.path.join(dir_dumi,'gene_co-occurrence_count.csv')
        
        Cij_df.to_csv(cij_dir)
        if verbose:
            print(f"The gene co-occurrence count (Cij_df) was saved at:\n '{cij_dir}\n")  
    
    return E_g, Cij_df, N

def phi_coefficient(E_g, Cij_df, N, gene_names, 
                    lambda_ridge = 0.01, out_directory=None):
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
    gene_names : list
            List with the name of the genes to consider in the analysis.
    lambda_ridge : float
        Lambda value for ridge regularisation in the calculation of the
        correlation matrix pseudo-inverse. 
    out_directory : str, optional
        Directory to save the output dataframes as csv files. 
        The default is None.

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

    phi = np.array((NCij - EiEj) / np.sqrt(EiEj*N_Ei*N_Ej), dtype=float)
    phi_df = pd.DataFrame(phi,index=gene_names,columns=gene_names, dtype=float)

    ## calculate the inverse/pseudoinverse
    rank = np.linalg.matrix_rank(phi)
    if rank < len(phi):
        print("***Warning***")
        print(f"The correlation matrix has {len(phi)} variables, and {rank} rank...")
        print("so, it is a singular matrix and the pseudoinverse will be computed for the partial correlation analysis")
        print("linear dependency might caused mathematical inestability in the computed scores...")

    ## I had to change the pseudo inverse calculation here.
    ## the original repo uses Moore-Penrose pseudo-invers,
    ## and that is causing me numerical stability issues...
    ## The correlation matrix is almost certainly always 
    ## (for gene correlation) rank deficient since there
    ## almost always will have substantially more genes than
    ## samples. I experimented with the Moore-Penrose pseudo
    ## inverse, and it indeed led to numerial stability issues
    ## (hugely negative values in the diagonal of the invserse,
    ## even if it was positive semidefinite). This is caused by 
    ## close to zero but negative eigen values in the correlation
    ## matrix that lead to the exploding values in the inverse
    ## when np uses SVD.
    ## So, I changed to another form of computation for the 
    ## pseudo inverse, and added some sanity checks about the
    ## eigenvalues of the correlation matrix.

    ## **********
    ## first method for the inverse: eigen value-based pseudoinverse
    eigenvalues, eigenvectors = np.linalg.eigh(phi)
    ## tol is the numerical tolerance for which the eigenvalues will be
    ## disregarded (set to zero). This should depend on the size of the matrix,
    ## the numerical precision of numpy, and the relative values for the eigen values
    ## so:size of the matrix  numpy precision     value relative to the eigen values scale
    tol = len(phi) * np.finfo(float).eps * max(abs(eigenvalues))
    inverse_eigenvalues = np.zeros_like(eigenvalues)
    ## only the eigen values above the tolerance treshold will be 
    ## used for the pseudo inverse computation, lower will be set to zero
    ## to avoind super small values exploding to large values in the 
    ## inverse of eigenvalues
    valid = eigenvalues > tol
    inverse_eigenvalues[valid] = 1 / eigenvalues[valid]

    phi_inv_eigen = np.matmul((eigenvectors * inverse_eigenvalues),eigenvectors.T)
    ## **********
    ## second method for the inverse: ridge regularisation

    phi_inv_ridge = np.linalg.inv(phi + lambda_ridge * np.eye(len(phi)))

    ## the commented out phi_inv calculation below is as in the original
    ## repo, so the version that led me to the mathematical stability
    ## issues
    ## phi_inv = np.linalg.pinv(phi)

    phi_inv_df_eigen = pd.DataFrame(phi_inv_eigen,index=gene_names,columns=gene_names, dtype=float)
    phi_inv_df_ridge = pd.DataFrame(phi_inv_ridge,index=gene_names,columns=gene_names, dtype=float)
    
    if not out_directory is None:
        # save phi_df and phi_inv to the out_directory as a csv file
        if not os.path.isdir(out_directory):
            os.mkdir(out_directory)
        dir_dumi = os.path.join(out_directory,'GeneCoOcurrance_outputs')
        if not os.path.isdir(dir_dumi):
                    os.mkdir(dir_dumi)
        phi_df.to_csv(os.path.join(dir_dumi,'genes_phi_correlation_score.csv'))
        phi_inv_df_eigen.to_csv(os.path.join(dir_dumi,'genes_phi_correlation_score_inverse.csv'))
        phi_inv_df_ridge.to_csv(os.path.join(dir_dumi,'genes_phi_correlation_score_inverse.csv'))
    return phi_df, phi_inv_df_eigen, phi_inv_df_ridge

def partial_correlation(pa_df, gene_names, 
                       out_directory=None, verbose=False):
    """
    This function computes the partial correlation matrix Wij.
                        Wij = ____P̲i̲j̲______
                              sqrt(Pii*Pjj)
    with
        P :  the (pseudo)inverse of the correlation matrix phi
    
    The script does this using two different approaches for the 
    computetion of the pseudoinverse: eigen value-truncation and
    ridge regularisation. Some more information about this is provided
    in comments in the "phi_coeficient" script.

    The purpose of this is to check if the same most-correlated genes
    are found using this two different approaches, since any of these
    can lead to bias in the partial correlation. Hence, consistenlty
     fidning the same relative correlation (in terms of the most 
     correlated features) using the two approaches, will serve as a
     sanity check. 
    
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
    Wij : pandas.DataFrame
        list with two pandas DataFrame with the partial corralation 
        matrix for the genes using the two approaches for the 
        inverse calculation.
    """    
    
    E_g, Cij_df, N = calc_dumi_terms(pa_df, gene_names)
    partial_correlation_matrices = []
    phi_df, phi_inv_df_eigen, phi_inv_df_ridge = phi_coefficient(E_g, Cij_df, N, gene_names)
    invs = [phi_inv_df_eigen, phi_inv_df_ridge]
    for phi_inv_df in invs:
        dumi_diag = phi_inv_df.values.diagonal()
        dumi_i = np.tile(dumi_diag[:, None], (1, len(dumi_diag)))
        dumi_j = dumi_i.T

        dumi = -1 *  phi_inv_df.values / (np.sqrt(dumi_i * dumi_j +1e-9))
        Wij = pd.DataFrame(dumi, columns = gene_names, index= gene_names)
        partial_correlation_matrices.append(Wij)
        del Wij, dumi_diag, dumi_i, dumi_j, dumi

    if not out_directory is None:
        # save Wij a csv file
        if not os.path.isdir(out_directory):
            os.mkdir(out_directory)
        partial_correlation_matrices[0].to_csv(os.path.join(out_directory,f'partial_correlation_matrix_eigen_method.csv'))
        partial_correlation_matrices[1].to_csv(os.path.join(out_directory,f'partial_correlation_matrix_ridge_method.csv'))
        
    return partial_correlation_matrices


def calc_mrs(Wij_df, top_correlated = 3):
    """
    Finds the gene that has the strongest partial correlation
    to each other gene.

    Parameters
    ----------
    Wij : pandas.DataFrame
        DataFrame with the partial corralation matrix 
        gene-pairwise
    top_correlated : int
        How many genes to return for the top correlated
        genes list

    Returns
    -------
    network_list : list
        List with the information for the maximum correlated genes for
        each gene.
    top_correlated : pd.DataFrame
        Data frame of the top most correlated genes for each gene.
    """    

    network_list = []
    top_genes = pd.DataFrame([],index=Wij_df.index, columns=[f"{top_correlated} top correlated genes"])

    gene_names = Wij_df.index

    for gene in gene_names:

        partial_corr = Wij_df[gene].drop(
            labels=gene)

        partial_corr = partial_corr.dropna()

        target = partial_corr.idxmax()

        value = partial_corr.loc[target]

        network_list.append([gene, target, float(value)])
        top_genes.loc[gene] = ", ".join(list(partial_corr.sort_values(ascending=False).iloc[:top_correlated].index))       

    return network_list, top_genes

def associated_genes_in_agreement(Wij_df, top_correlated = 3):



    return 
