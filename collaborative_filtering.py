import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')


class InternshipRecommender:
    def __init__(self):
        self.students_df = self.load_students()
        self.internships_df = self.load_internships()
        self.ratings_df = self.load_ratings()
        self.user_item_matrix = self.create_user_item_matrix()

    def load_students(self):
        data = {
            'student_id': ['S001', 'S002', 'S003', 'S004', 'S005'],
            'name': ['Alice', 'Bob', 'Charlie', 'Diana', 'Eve'],
            'skills': [
                ['python', 'machine learning', 'data science'],
                ['java', 'spring boot', 'sql'],
                ['python', 'django', 'javascript'],
                ['python', 'deep learning', 'computer vision'],
                ['java', 'android', 'kotlin']
            ],
            'domain': ['AI', 'Web', 'Web', 'AI', 'Mobile'],
            'experience_level': ['intermediate', 'beginner', 'intermediate', 'advanced', 'beginner']
        }
        return pd.DataFrame(data)

    def load_internships(self):
        data = {
            'internship_id': ['I001', 'I002', 'I003', 'I004', 'I005'],
            'title': [
                'AI Intern',
                'Java Developer',
                'Full Stack Developer',
                'Data Scientist',
                'Android Developer'
            ],
            'required_skills': [
                ['python', 'machine learning', 'tensorflow'],
                ['java', 'spring boot', 'sql'],
                ['python', 'django', 'javascript', 'react'],
                ['python', 'data science', 'pandas', 'scikit-learn'],
                ['java', 'android', 'kotlin']
            ],
            'domain': ['AI', 'Web', 'Web', 'AI', 'Mobile'],
            'duration': ['3 months', '6 months', '3 months', '6 months', '3 months']
        }
        return pd.DataFrame(data)

    def load_ratings(self):
        data = {
            'student_id': ['S001', 'S001', 'S002', 'S002', 'S003', 'S003', 'S004', 'S004', 'S005'],
            'internship_id': ['I001', 'I003', 'I002', 'I004', 'I001', 'I003', 'I001', 'I004', 'I002'],
            'rating': [5, 4, 5, 3, 4, 5, 5, 4, 3]
        }
        return pd.DataFrame(data)

    def create_user_item_matrix(self, ratings_df=None):
        """Create user-item rating matrix. Accepts an optional ratings_df
        so the same method can build a matrix from a train split for
        evaluation purposes."""
        df = ratings_df if ratings_df is not None else self.ratings_df
        matrix = df.pivot_table(
            index='student_id',
            columns='internship_id',
            values='rating'
        ).reindex(
            index=self.students_df['student_id'],
            columns=self.internships_df['internship_id']
        ).fillna(0)
        return matrix

    def collaborative_filtering(self, student_id, top_n=3, matrix=None):
        """Recommend internships using user-based collaborative filtering.

        matrix: optional user-item matrix override (used during evaluation
        so we can score against a held-out test set without leaking it
        into training).
        """
        uim = matrix if matrix is not None else self.user_item_matrix

        if student_id not in uim.index:
            return "Student not found"

        student_ratings = uim.loc[student_id]

        similarities = cosine_similarity([student_ratings], uim.values)[0]

        similar_order = np.argsort(similarities)[::-1]
        similar_students = [i for i in similar_order if uim.index[i] != student_id][:5]

        recommendations = {}
        for idx in similar_students:
            similar_student_id = uim.index[idx]
            similar_ratings = uim.loc[similar_student_id]

            for internship, rating in similar_ratings.items():
                if student_ratings[internship] == 0 and rating > 0:
                    recommendations.setdefault(internship, []).append(rating)

        avg_recommendations = {k: np.mean(v) for k, v in recommendations.items()}

        sorted_recs = sorted(avg_recommendations.items(), key=lambda x: x[1], reverse=True)[:top_n]

        result = []
        for internship_id, score in sorted_recs:
            internship = self.internships_df[self.internships_df['internship_id'] == internship_id].iloc[0]
            result.append({
                'internship_id': internship_id,
                'title': internship['title'],
                'domain': internship['domain'],
                'predicted_score': round(score, 2)
            })
        return result

    def content_based_filtering(self, student_id, top_n=3):
        """Recommend internships using content-based filtering."""
        if student_id not in self.students_df['student_id'].values:
            return "Student not found"

        student = self.students_df[self.students_df['student_id'] == student_id].iloc[0]

        internship_texts = [
            ' '.join(row['required_skills']) + ' ' + row['domain']
            for _, row in self.internships_df.iterrows()
        ]

        vectorizer = TfidfVectorizer()
        internship_vectors = vectorizer.fit_transform(internship_texts)

        student_skills = ' '.join(student['skills']) + ' ' + student['domain']
        student_vector = vectorizer.transform([student_skills])

        similarities = cosine_similarity(student_vector, internship_vectors)[0]
        top_indices = np.argsort(similarities)[::-1][:top_n]

        result = []
        for idx in top_indices:
            internship = self.internships_df.iloc[idx]
            result.append({
                'internship_id': internship['internship_id'],
                'title': internship['title'],
                'domain': internship['domain'],
                'similarity_score': round(similarities[idx], 3)
            })
        return result

    def hybrid_recommendation(self, student_id, top_n=3):
        """Combine collaborative and content-based filtering."""
        collab_recs = self.collaborative_filtering(student_id, top_n * 2)
        content_recs = self.content_based_filtering(student_id, top_n * 2)

        if isinstance(collab_recs, str):
            collab_recs = []
        if isinstance(content_recs, str):
            content_recs = []

        combined = {}
        weight_collab = 0.6
        weight_content = 0.4

        for rec in collab_recs:
            combined[rec['internship_id']] = {
                'title': rec['title'],
                'domain': rec['domain'],
                'score': rec.get('predicted_score', 0) * weight_collab
            }

        for rec in content_recs:
            if rec['internship_id'] in combined:
                combined[rec['internship_id']]['score'] += rec['similarity_score'] * weight_content
            else:
                combined[rec['internship_id']] = {
                    'title': rec['title'],
                    'domain': rec['domain'],
                    'score': rec['similarity_score'] * weight_content
                }

        sorted_recs = sorted(combined.items(), key=lambda x: x[1]['score'], reverse=True)[:top_n]

        result = []
        for internship_id, data in sorted_recs:
            result.append({
                'internship_id': internship_id,
                'title': data['title'],
                'domain': data['domain'],
                'combined_score': round(data['score'], 3)
            })
        return result

    def evaluate(self, test_size=0.3, top_k=3, random_state=42):
        """
        Splits the ratings into train/test, rebuilds the user-item matrix
        from the TRAIN ratings only, then:

          - RMSE: for each (student, internship) rating held out in the
            test set, predicts a rating using the average rating given by
            similar users (user-based CF), then compares to the true
            rating.

          - Precision@K / Recall@K: for each student, checks whether the
            internships they rated highly (>=4) in the test set appear in
            their top-K collaborative filtering recommendations built
            from the train set.
        """
        train_df, test_df = train_test_split(
            self.ratings_df, test_size=test_size, random_state=random_state
        )

        train_matrix = self.create_user_item_matrix(train_df)

        squared_errors = []
        for _, row in test_df.iterrows():
            student_id, internship_id, true_rating = row['student_id'], row['internship_id'], row['rating']

            if student_id not in train_matrix.index:
                continue

            student_ratings = train_matrix.loc[student_id]
            similarities = cosine_similarity([student_ratings], train_matrix.values)[0]

            similar_order = np.argsort(similarities)[::-1]
            similar_students = [i for i in similar_order if train_matrix.index[i] != student_id][:5]

            neighbor_ratings = [
                train_matrix.loc[train_matrix.index[idx], internship_id]
                for idx in similar_students
                if train_matrix.loc[train_matrix.index[idx], internship_id] > 0
            ]

            if not neighbor_ratings:
                continue  

            predicted_rating = np.mean(neighbor_ratings)
            squared_errors.append((predicted_rating - true_rating) ** 2)

        rmse = np.sqrt(np.mean(squared_errors)) if squared_errors else float('nan')

        precisions, recalls = [], []
        RELEVANCE_THRESHOLD = 4 

        for student_id in test_df['student_id'].unique():
            relevant_items = set(
                test_df[
                    (test_df['student_id'] == student_id) &
                    (test_df['rating'] >= RELEVANCE_THRESHOLD)
                ]['internship_id']
            )
            if not relevant_items:
                continue
            if student_id not in train_matrix.index:
                continue

            recs = self.collaborative_filtering(student_id, top_n=top_k, matrix=train_matrix)
            if isinstance(recs, str):
                recommended_items = set()
            else:
                recommended_items = {r['internship_id'] for r in recs}

            hits = relevant_items & recommended_items
            precision = len(hits) / len(recommended_items) if recommended_items else 0.0
            recall = len(hits) / len(relevant_items) if relevant_items else 0.0

            precisions.append(precision)
            recalls.append(recall)

        avg_precision = np.mean(precisions) if precisions else float('nan')
        avg_recall = np.mean(recalls) if recalls else float('nan')

        return {
            'RMSE': round(rmse, 3) if not np.isnan(rmse) else 'N/A (dataset too small)',
            f'Precision@{top_k}': round(avg_precision, 3) if not np.isnan(avg_precision) else 'N/A',
            f'Recall@{top_k}': round(avg_recall, 3) if not np.isnan(avg_recall) else 'N/A',
            'test_size': len(test_df),
            'train_size': len(train_df)
        }
if __name__ == "__main__":
    recommender = InternshipRecommender()

    student_id = 'S001'
    print(f"🎯 Recommendations for Student {student_id}:\n")

    print("📊 Collaborative Filtering:")
    for rec in recommender.collaborative_filtering(student_id):
        print(f"   - {rec['title']} ({rec['domain']}) | predicted score: {rec['predicted_score']}")

    print("\n📊 Content-Based Filtering:")
    for rec in recommender.content_based_filtering(student_id):
        print(f"   - {rec['title']} ({rec['domain']}) | similarity: {rec['similarity_score']}")

    print("\n📊 Hybrid Recommendation:")
    for rec in recommender.hybrid_recommendation(student_id):
        print(f"   - {rec['title']} ({rec['domain']}) | combined score: {rec['combined_score']}")

    print("\n📈 Evaluation Report (RMSE / Precision / Recall):")
    report = recommender.evaluate(test_size=0.3, top_k=3)
    for metric, value in report.items():
        print(f"   - {metric}: {value}")

    print("\nNote: this toy dataset has only 5 students / 5 internships / 9 ratings,")
    print("so evaluation numbers will be noisy — that's expected and worth mentioning")
    print("in your write-up as a real-world limitation (cold-start, sparse data).")