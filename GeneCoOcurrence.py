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
def calc_pearson_terms(out_directory, pa_df, gene_names):
 

    ## E_g is a pd.Series(gene:number of samples containing gene)
    E_g = pa_df.sum(axis=0)
        
    N = len(pa_df.index) #number of samples
    
    ## Cij = Number of samples containing both i and j. 
    Cij_df = pd.DataFrame([], index=gene_names, columns=gene_names)
    ## ******** I changed the logic of all this operation to make
    ## ******** it a bit more efficient... the result is the same as the original
    ## ******** implementation
    for i in range(1,len(gene_names)):
        g1 = gene_names[i]
        for j in range(1+gene_names.index(g1),len(gene_names)):
            g2 = gene_names[j]
            Cij_df.loc[g1,g2] = sum((pa_df[g1]==1) & (pa_df[g2]==1))    
    
    # write Cij_df to disk
    cij_dir=os.path.join(out_directory,'GeneCoOcurrance_outputs','gene_co-occurrence_count.csv')
    Cij_df.to_csv(cij_dir)
    print("Wrote 'Cij_df.csv' aka # species with both gene 'i' & gene 'j' to '{}".format(cij_dir + '\n')) 
    # Debug print(Cij, index, df.loc[index, "species"]) 
    
    return E_g, N, Cij_df

########################################################################################################################
#this function calculates pearson correlation values
#FUNCTION: pearson_corr_calc(flag_values, pa_df, gene_names, E_i, N, Cij_df), returns Cij_df (matrix of pearson correlations)
def pearson_corr_calc(flag_values, pa_df, gene_names, E_i, N, Cij_df):
    #Rij = Pearson Correlation Values of gene i to j. stored in Rij_df
    Rij_df = pd.DataFrame(index=gene_names, columns=gene_names, dtype = float)

    # Calculate all Rij permutations. Move through Cij _df columns L to R, stopping at each column to 
    # calculate current column in relationship to following columns.
        # Loop through all columns except last
    for column_index, column_name in enumerate(gene_names[0:-1]):
        print(column_name)
        # Loop through all columns to the right of current column (column_index), so column_index + 1 = column to right
        for column_to_right_index, column_to_right_name in enumerate(gene_names[column_index+1:]):
            current_Cij = Cij_df.loc[column_name, column_to_right_name]
            current_E_i = E_i[column_name]
            current_E_j = E_i[column_to_right_name]
            Rij_df.at[column_name, column_to_right_name] = ((current_Cij * N) - (current_E_i * current_E_j)) / (
                    math.sqrt(current_E_i) * math.sqrt(current_E_j) * math.sqrt(N-current_E_i) * math.sqrt(N-current_E_j))
    # write Rij_df to disk
    rij_triangle_dir=os.path.join(flag_values['output'],'02_correlation','Rij_df_triangle.csv')
    Rij_df.to_csv(rij_triangle_dir)
    print("->Wrote 'Rij_df_triangle.csv' aka Pearson Correlations to '{}".format(rij_triangle_dir + '\n'))
            
    # Convert Rij_df from a triangle matrix into a symmetrical matrix. We need this to create our inverse matrix later.
    for column in gene_names:
        for row in gene_names:
            # Create main diagonal of 0's
            if column == row:
                Rij_df.loc[column, row]=1
            # Transpose rows/columns with columns/rows to fill in bottom triangles
            else:
                Rij_df.loc[row, column] = Rij_df.loc[column, row]
    # write Rij_df symmetrical to disk
    rij_sym_dir=os.path.join(flag_values['output'], '02_correlation', 'Rij_df_symmetrical.csv')
    Rij_df.to_csv(rij_sym_dir)
    print("->Wrote 'Rij_df_symmetrical.csv' to '{}".format(rij_sym_dir + '\n'))
    
    # Create inverse matrix from symmetrical Rij matrix
    Rij_inverse_df = pd.DataFrame(np.linalg.pinv(Rij_df.values), Rij_df.columns, Rij_df.index)

    # write Rij_inverse_df to disk
    Rij_inverse_dir=os.path.join(flag_values['output'],'02_correlation','Rij_inverse_df.csv')
    Rij_inverse_df.to_csv(Rij_inverse_dir)
    print("->Wrote 'Rij_inverse_df.csv' to '{}".format(Rij_inverse_dir + '\n'))
    
    # Verify matrix multiplication results in the identity matrix.
#    identify_matrix_test = Rij_inverse_df.dot(Rij_df)
    return Rij_inverse_df