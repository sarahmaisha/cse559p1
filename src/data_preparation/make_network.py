import networkx as nx
import pandas as pd
from pathlib import Path
from itertools import combinations
import json

path_to_raw_data = Path("raw_datasets")
path_to_cell_line_graphs = Path("graphs")
path_to_curated_data = Path("curated_data")
path_to_cell_lines = path_to_curated_data / "cell_lines"
path_to_drug_responses = path_to_curated_data / "drug_responses"
path_to_interactions = path_to_curated_data / "interactions"

# Constructs the cell line graph from disk
def construct_graph(sanger_id) -> nx.Graph:
    cell_graph = nx.read_graphml(path_to_cell_line_graphs / f"{sanger_id}.graphml")
    with open(path_to_interactions / "interaction_edges.json", "r") as file:
        edge_list = json.load(file)
        cell_graph.add_weighted_edges_from(edge_list)
    return cell_graph

# Constructs a network from a gene panel and interaction list. Writes to file
def write_gene_protein_network(sanger_id, genes):
    gene_graph = nx.Graph()
    gene_graph.add_nodes_from(genes)
    nx.write_graphml(gene_graph, path_to_cell_line_graphs / f"{sanger_id}.graphml")

# Constructs all gene-protein networks from a list of cell lines
def make_gene_protein_networks():
    response_cell_line_df = pd.read_csv(path_to_drug_responses / "ResponseCellLineMerge.csv")
    cell_lines = pd.read_csv(path_to_cell_lines / "CellLinesLandmarkGenes.csv")

    for _,row in cell_lines.iterrows():
        cell_line_response = response_cell_line_df.loc[response_cell_line_df["ModelID"] == row.iloc[0], 'SANGER_MODEL_ID']
        if not cell_line_response.empty:
            sanger_id = cell_line_response.iloc[0]
            # Get the node values from gene tpm
            gene_scores = []
            genes = row.iloc[1:]
            for gene, tpm in genes.items():
                gene_scores.append((gene, {"tpm_norm" : round(tpm,3)}))

            write_gene_protein_network(sanger_id, gene_scores)

# Builds an interaction list of genes by taking isoform protein interactions an mapping it to
# genes from the curated gene panel.
def build_interaction_list():
    cell_lines = pd.read_csv(path_to_cell_lines / "CellLinesLandmarkGenes.csv")
    protein_interactions = pd.read_csv(path_to_interactions / "preferred.name.interactions.txt", sep=r"\s+")
    interaction_dict = dict(zip(zip(protein_interactions["protein1"], protein_interactions["protein2"]),protein_interactions["combined_score"]))

    gene_names = cell_lines.columns.to_list()[1:]
    interaction_list = []

    for gene1, gene2 in list(combinations(gene_names,2)):
        n1 = gene1.strip().split()[0]
        n2 = gene2.strip().split()[0]

        if (n1, n2) in interaction_dict or (n1, n2) in interaction_dict:
            interaction_score = interaction_dict[(n1,n2)]
            interaction_list.append((gene1, gene2, interaction_score))

    with open(path_to_interactions / "interaction_edges.json", "w") as file:
        json.dump(interaction_list, file, indent=4)

# Replaces protein IDs in interaction dataset with preferred names, which maps to gene panel.
def interaction_scores_preferred_names():

    protein_info = pd.read_csv(path_to_raw_data / "9606.protein.info.v12.0.txt",sep="\t")

    protein_interactions = pd.read_csv(path_to_raw_data / "9606.protein.links.v12.5.txt",sep=r"\s+")

    id_to_preferred = protein_info.set_index("#string_protein_id")["preferred_name"]

    protein_interactions["protein1"] = protein_interactions["protein1"].map(id_to_preferred)
    protein_interactions["protein2"] = protein_interactions["protein2"].map(id_to_preferred)

    protein_interactions.to_csv(path_to_interactions / "preferred.name.interactions.txt",sep=" ",index=False)

if __name__ == "__main__":
    interaction_scores_preferred_names()
    build_interaction_list()