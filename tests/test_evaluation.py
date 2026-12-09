import math
import unittest

import pandas as pd
from src.evaluation import assert_temporal_split, build_truth, ranking_metrics, measure_model
from src.matrix_storage import CSR
from src.recommenders import PopularityRecommender, UserBasedRecommender


class EvaluationTests(unittest.TestCase):
    def test_ranking_metrics(self):
        p,r,n=ranking_metrics([1,2,3],{2,3},3)
        self.assertAlmostEqual(p,2/3); self.assertEqual(r,1)
        self.assertAlmostEqual(n,(1/math.log2(3)+1/math.log2(4))/(1+1/math.log2(3)))
        self.assertEqual(ranking_metrics([1],set(),2),(0.0,None,None))
        with self.assertRaises(ValueError): ranking_metrics([1,1],{1},2)

    def test_temporal_and_full_train_exclusion(self):
        train=pd.DataFrame({'user_index':[1,1], 'track_index':[10,20], 'timestamp':pd.to_datetime(['2020-01-01','2020-01-02'])})
        held=pd.DataFrame({'user_index':[1,1,1,2], 'track_index':[10,30,30,40], 'timestamp':pd.to_datetime(['2020-02-01']*4)})
        assert_temporal_split(train,held)
        users,all_new,eligible,counts,seen,stats=build_truth(train,held,[10,30])
        self.assertEqual(users,[1,2]); self.assertEqual(all_new[1],{30}); self.assertEqual(all_new[2],{40})
        self.assertEqual(eligible[1],{30}); self.assertEqual(eligible[2],set()); self.assertEqual(counts[(1,30)],2)
        self.assertEqual(stats['cold_users'],1); self.assertEqual(stats['new_pairs_outside_catalog'],1)
        with self.assertRaises(ValueError): assert_temporal_split(held,train)
        with self.assertRaises(ValueError): assert_temporal_split(train,train)

    def test_coverage_fallback_and_no_rating_override(self):
        csr=CSR([[5,5],[3,3],[4,4],[0,5]], [10,11,12,13], [1,2])
        model=UserBasedRecommender(csr)
        train=pd.DataFrame({'user_index':[1,1,1,2,2,2,2], 'track_index':[10,11,12,10,11,12,13]})
        held=pd.DataFrame({'user_index':[1,3], 'track_index':[13,13]})
        users,_,eligible,counts,seen,_=build_truth(train,held,csr.track_ids)
        rows=measure_model(model,'user',users,eligible,counts,seen,csr.track_ids,0)
        r=next(x for x in rows if x['k']==10 and not x['fallback'])
        self.assertEqual(r['eligible_target_pairs'],2)
        self.assertEqual(r['prediction_pairs'],1)
        self.assertEqual(r['prediction_coverage'],.5)
        # Оценка 13 прогнозируется как 4 + 5 - 4.25 = 4.75; фактическое предпочтение 1.
        self.assertAlmostEqual(r['mae'],3.75)
        pop=measure_model(PopularityRecommender(csr),'popularity',users,eligible,counts,seen,csr.track_ids,0)
        self.assertEqual(next(x for x in pop if x['k']==10)['prediction_coverage'],1)


if __name__ == '__main__': unittest.main()
