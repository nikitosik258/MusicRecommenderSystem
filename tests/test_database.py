import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.database import Database
from src.app_data import effective_ratings, recommend_for_session
from src.matrix_storage import CSR
from src.recommenders import PopularityRecommender, UserBasedRecommender, ItemBasedRecommender

ROOT=Path(__file__).resolve().parents[1]


class DatabaseTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=ROOT)
        self.path=Path(self.tmp.name)/'data.sqlite3'
        self.db=Database(self.path)
        self.db.ensure_dataset_users([1,2])

    def tearDown(self): self.tmp.cleanup()

    def test_profiles_unique_and_injection_safe(self):
        one=self.db.create_user("'; DROP TABLE profiles; --")
        two=self.db.create_user("'; DROP TABLE profiles; --")
        self.assertNotEqual(one,two)
        self.assertEqual(len(self.db.list_profiles()),4)
        self.db.ensure_dataset_users([1,2])
        self.assertEqual(len(self.db.list_profiles()),4)
        with self.assertRaises(ValueError): self.db.create_user('   ')

    def test_crud_persistence_and_isolation(self):
        p=self.db.create_user('Alice'); q=self.db.create_user('Bob')
        self.db.set_rating(p,10,5); self.db.set_rating(p,10,2); self.db.set_rating(q,10,4)
        self.assertEqual(self.db.get_edits(p),{10:2}); self.assertEqual(self.db.get_edits(q),{10:4})
        self.db.delete_rating(p,10); self.assertEqual(self.db.get_edits(p),{10:None})
        self.db.restore_preference(p,10); self.assertEqual(self.db.get_edits(p),{})
        self.assertEqual(self.db.get_changes(p)[10]['state'],'restored')
        with self.db.connect() as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM preferences WHERE profile_id=? AND track_index=?',(p,10)).fetchone()[0],1)
        code = "import sys; from src.database import Database; d=Database(sys.argv[1]); print(d.get_changes(sys.argv[2])[10]['state']); print(d.get_edits(sys.argv[3])[10])"
        result=subprocess.run([sys.executable,'-c',code,str(self.path),p,q],cwd=ROOT,capture_output=True,text=True,check=True)
        self.assertEqual(result.stdout.splitlines(),['restored','4'])

    def test_existing_preference_removal_and_restore_recommendations(self):
        matrix=CSR([[5,5],[4,4],[3,3],[0,5]],[10,11,12,13],[1,2])
        p='existing:1'; baseline={10:5,11:4,12:3}
        for cls in (PopularityRecommender,UserBasedRecommender,ItemBasedRecommender):
            model=cls(matrix)
            self.db.set_rating(p,10,2)
            self.assertEqual(effective_ratings(baseline,self.db.get_edits(p))[10]['value'],2)
            self.assertNotIn(10,[x.track_index for x in recommend_for_session(model,1,self.db.get_edits(p),10)])
            self.db.delete_rating(p,10)
            self.assertIn(10,[x.track_index for x in recommend_for_session(model,1,self.db.get_edits(p),10)])
            self.db.restore_preference(p,10)
            self.assertNotIn(10,[x.track_index for x in recommend_for_session(model,1,self.db.get_edits(p),10)])
            self.assertEqual(effective_ratings(baseline,self.db.get_edits(p))[10]['origin'],'Расчётное')
        self.assertEqual(matrix.get(0,0),5)

    def test_invalid_and_foreign_key(self):
        with self.assertRaises(ValueError): self.db.set_rating('existing:1',1,6)
        with self.assertRaises(ValueError): self.db.set_rating('existing:1',1,True)
        with self.assertRaises(sqlite3.IntegrityError): self.db.set_rating('unknown',1,5)


if __name__=='__main__': unittest.main()
