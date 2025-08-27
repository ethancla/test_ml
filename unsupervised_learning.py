import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from preprocessing import ProcessData

class Unsupervised:
    def __init__(self):
        processor = ProcessData()
        processor.load_data()
        processor.clean_data()
        self.X_trained, _, _, _ = processor.prepare_features()
        print(f"working with {self.X_trained.shape[0]} rows and {self.X_trained.shape[1]} features")

    def find_opt_components(self):
        variance_ratios = []
        max_components = min(20, sum(self.X_trained))

        for n in range(1, max_components):
            pca = PCA(n_components=n)
            pca.fit(self.X_trained)
            variance_ratios.append(sum(pca.explained_variance_ratio_))

        plt.plot(range(1, max_components), variance_ratios)
        plt.xlabel('Number of components')
        plt.ylabel('Variance Ratios')
        plt.title('Find Optimal NUmber of COmponetns')
        plt.show()

    def pca(self):
        ''' PCA: Find most important (principal) variables/information in data 
            Dimensionality reduction: visualizing high dimensional data
            in a lower dimensional space'''
        
        pca = PCA(n_components=5)
        X_pca = pca.fit_transform(self.X_trained)

        # See how much info we kept
        print(f"PCA kept {sum(pca.explained_variance_ratio)}")

        for n in range(1, 5):
            print(f"Component {n}: {pca.explained_variance_ratio_[n]}")

        return X_pca
    
    def kmeans(self, k=3):
        ''' K-means: Group similar data points together'''
        kmeans = KMeans(n_clusters=k, random_state=42)

        # Fit and predict clusters
        clusters = kmeans.fit_predict(self.X_train)

        # Visualize with PCA
        X_pca = self.simple_pca()

        plt.figure(figsize=(8,6))
        plt.scatter(X_pca[:,0], X_pca[:,1], c=clusters, cmap='tab10', alpha=0.6)
        plt.xlabel('PC1')
        plt.ylabel('PC2')
        plt.title(f'K-means: {k} clusters found')

        # Show cluster centers
        pca_temp = PCA(n_components=2)
        pca_temp.fit(self.X_train)
        centers_pca = pca_temp.transform(kmeans.cluster_centers_)
        plt.scatter(centers_pca[:,0], centers_pca[:,1],
                    c='red', marker='X', s=200, label='Centers')
        plt.legend()
        plt.show()

        print(f"Found {k} clusters")
        print(f"Cluster sizes: {np.bincount(clusters)}")

        return clusters
    
    def tsne(self):
        '''t-SNE: Better visualization of data clusters'''
        # Use subset for speed (t-SNE is slow)
        subset = self.X_train[:1000]

        tsne = TSNE(n_components=2, random_state=42, perplexity=30)

        X_tsne = tsne.fit_transform(subset)

        plt.figure(figsize=(8,6))
        plt.scatter(X_tsne[:,0], X_tsne[:,1], alpha=0.6)
        plt.xlabel('t-SNE 1')
        plt.ylabel('t-SNE 2')
        plt.title('t-SNE: Better cluster visualization')
        plt.show()

        print("t-SNE shows local structure better than PCA")
        return X_tsne