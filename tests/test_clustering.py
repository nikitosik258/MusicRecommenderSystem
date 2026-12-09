import unittest

from src.clustering import agglomerative_clustering, find_maximum_above_diagonal, rebuild_matrix, similarity_between_clusters
from src.matrix_storage import CSR
from src.recommenders import UserBasedRecommender
from src.similarity import SimilarityMatrix


class ClusteringTests(unittest.TestCase):
    def setUp(self):
        self.sim = SimilarityMatrix([101, 202, 303, 404], 'upper')
        for i,j,v in [(0,1,.9), (1,2,.8), (0,2,.2), (0,3,.1), (1,3,.1), (2,3,.1)]:
            self.sim.set_pair(i,j,v)
        self.index = {x:i for i,x in enumerate(self.sim.ids)}

    def test_max_link_and_rebuild(self):
        self.assertEqual(similarity_between_clusters([101,202], [303], self.sim, self.index), .8)
        m = rebuild_matrix([[101,202],[303],[404]], self.sim, self.index)
        self.assertEqual(m, [[0,.8,.1],[.8,0,.1],[.1,.1,0]])
        self.assertEqual(find_maximum_above_diagonal(m), (.8,0,1))
        self.assertEqual(find_maximum_above_diagonal([[0]]), (None,None,None))
        with self.assertRaises(ValueError): find_maximum_above_diagonal([[0,1]])

    def test_threshold_max_chain_and_partition(self):
        for threshold, expected in [(.91, [[101],[202],[303],[404]]), (.9, [[101,202],[303],[404]]),
                                     (.8, [[101,202,303],[404]]), (.1, [[101,202,303,404]])]:
            result = agglomerative_clustering(self.sim, threshold)
            self.assertEqual(result, expected)
            members = [x for cluster in result for x in cluster]
            self.assertEqual(len(members), len(set(members)))
            self.assertEqual(set(members), set(self.sim.ids))
        self.assertEqual(agglomerative_clustering(SimilarityMatrix([], 'upper'), .5), [])
        self.assertEqual(agglomerative_clustering(SimilarityMatrix([99], 'upper'), .5), [[99]])
        self.assertEqual(agglomerative_clustering(SimilarityMatrix([1, 2, 3], 'upper'), 0), [[1, 2, 3]])
        with self.assertRaises(ValueError): agglomerative_clustering(self.sim, float('nan'))

    def test_optional_user_mode_and_cold_start(self):
        matrix = CSR([[5,5,0],[4,4,0],[3,3,0],[0,5,5]], [1,2,3,4], [10,20,30])
        normal = UserBasedRecommender(matrix)
        clustered = UserBasedRecommender(matrix, cluster_threshold=.5)
        d0, d1 = {}, {}
        plain = normal.recommend(10, diagnostics=d0)
        restricted = clustered.recommend(10, diagnostics=d1)
        self.assertTrue(plain and restricted)
        self.assertEqual(plain[0].track_index, restricted[0].track_index)
        self.assertLessEqual(d1['active_neighbors_considered'], d0['active_neighbors_considered'])
        cold = clustered.recommend(999, known_preferences={1:5,2:4,3:3})
        self.assertTrue(cold and all(x.source == 'popularity' for x in cold))
        no_cluster = UserBasedRecommender(matrix, cluster_threshold=1.0)
        self.assertTrue(all(x.source == 'popularity' for x in no_cluster.recommend(10)))
        all_joined = UserBasedRecommender(matrix, cluster_threshold=0)
        self.assertEqual(normal.recommend(10), all_joined.recommend(10))


if __name__ == '__main__':
    unittest.main()
