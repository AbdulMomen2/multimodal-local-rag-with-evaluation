from langchain_community.vectorstores import FAISS
from langchain.schema import Document
from helper import get_embedding
import numpy as np
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from ingesion_pipeline import load_faiss_index, load_tfidf_data


def semantic_search(query, index_path="faiss_index", k=15):
    """Semantic search using vector similarity"""
    vector_store = load_faiss_index(index_path)
    
    try:
        results = vector_store.similarity_search_with_score(query, k=k)
        
        formatted_results = []
        for doc, score in results:
            # Convert FAISS distance to similarity score
            normalized_score = 1.0 / (1.0 + score)
            
            result = {
                "content": doc.page_content,
                "score": float(normalized_score),
                "metadata": doc.metadata,
                "search_type": "semantic"
            }
            formatted_results.append(result)
        
        return formatted_results
    except Exception as e:
        print(f"Error during semantic search: {str(e)}")
        return []


def keyword_search(query, index_path="faiss_index", k=10):
    """Keyword search using TF-IDF"""
    tfidf_data = load_tfidf_data(index_path)
    
    if not tfidf_data:
        return []
    
    try:
        query_vector = tfidf_data['vectorizer'].transform([query])
        similarity_scores = cosine_similarity(query_vector, tfidf_data['matrix']).flatten()
        top_indices = similarity_scores.argsort()[-k:][::-1]
        
        formatted_results = []
        for idx in top_indices:
            if similarity_scores[idx] > 0.01:  
                doc = tfidf_data['documents'][idx]
                result = {
                    "content": doc.page_content,
                    "score": float(similarity_scores[idx]),
                    "metadata": doc.metadata,
                    "search_type": "keyword"
                }
                formatted_results.append(result)
        
        return formatted_results
    except Exception as e:
        print(f"Error during keyword search: {str(e)}")
        return []


def hybrid_search(query, index_path="faiss_index", k=10, semantic_weight=0.6, keyword_weight=0.4):
    """Hybrid search combining semantic and keyword results"""
    semantic_results = semantic_search(query, index_path, k=k*2)
    keyword_results = keyword_search(query, index_path, k=k*2)
    
    if not semantic_results and not keyword_results:
        return []
    
    all_results = {}
    
    # Normalize semantic scores
    if semantic_results:
        max_sem = max(r['score'] for r in semantic_results)
        min_sem = min(r['score'] for r in semantic_results)
        sem_range = max_sem - min_sem if max_sem != min_sem else 1.0
    
    # Normalize keyword scores
    if keyword_results:
        max_key = max(r['score'] for r in keyword_results)
        min_key = min(r['score'] for r in keyword_results)
        key_range = max_key - min_key if max_key != min_key else 1.0
    
    # Add semantic results
    for result in semantic_results:
        doc_id = result['metadata']['chunk_id']
        norm_score = (result['score'] - min_sem) / sem_range if semantic_results else 0
        all_results[doc_id] = {
            'content': result['content'],
            'metadata': result['metadata'],
            'semantic_score': norm_score,
            'keyword_score': 0.0
        }
    
    # Add keyword results
    for result in keyword_results:
        doc_id = result['metadata']['chunk_id']
        norm_score = (result['score'] - min_key) / key_range if keyword_results else 0
        if doc_id in all_results:
            all_results[doc_id]['keyword_score'] = norm_score
        else:
            all_results[doc_id] = {
                'content': result['content'],
                'metadata': result['metadata'],
                'semantic_score': 0.0,
                'keyword_score': norm_score
            }
    
    # Calculate hybrid scores
    hybrid_results = []
    for doc_id, data in all_results.items():
        hybrid_score = (semantic_weight * data['semantic_score']) + (keyword_weight * data['keyword_score'])
        
        result = {
            "content": data['content'],
            "score": float(hybrid_score),
            "metadata": data['metadata'],
            "search_type": "hybrid",
            "semantic_score": data['semantic_score'],
            "keyword_score": data['keyword_score']
        }
        hybrid_results.append(result)
    
    # Sort by hybrid score and return top k
    hybrid_results.sort(key=lambda x: x['score'], reverse=True)
    return hybrid_results[:k]


def search_faiss_index(query, index_path="faiss_index", k=5, search_type="semantic", content_type_filter=None):
    """Main search function supporting different search strategies"""
    
    # Choose search method
    if search_type == "semantic":
        results = semantic_search(query, index_path, k)
    elif search_type == "keyword":
        results = keyword_search(query, index_path, k)
    elif search_type == "hybrid":
        results = hybrid_search(query, index_path, k)
    else:
        results = semantic_search(query, index_path, k)
    
    # Apply content type filter if specified
    if content_type_filter:
        filtered_results = []
        for result in results:
            if result['metadata'].get("content_type") == content_type_filter:
                filtered_results.append(result)
        return filtered_results
    
    return results


def enhanced_query_processing(query):
    """Enhance query based on general intent patterns"""
    query_lower = query.lower()
    
    # General table/data intent keywords
    table_keywords = ['table', 'score', 'comparison', 'results', 'data', 'statistics', 
                     'performance', 'benchmark', 'metrics', 'numbers', 'evaluate', 
                     'compare', 'analysis', 'experimental', 'test results']
    
    # General visual/diagram intent keywords
    visual_keywords = ['diagram', 'figure', 'image', 'visual', 'illustration', 
                      'chart', 'graph', 'architecture', 'structure', 'flow', 
                      'schematic', 'picture', 'drawing', 'model diagram']
    
    # Detect intent based on keywords
    if any(word in query_lower for word in table_keywords):
        return query, ['table', 'text']
    elif any(word in query_lower for word in visual_keywords):
        return query, ['image', 'text']
    else:
        return query, None


def search_with_content_types(query, content_types=None, index_path="faiss_index", k=5):
    """Search for specific content types"""
    if not content_types:
        return search_faiss_index(query, index_path, k=k, search_type="hybrid")
    
    all_results = []
    for content_type in content_types:
        results = search_faiss_index(query, index_path, k=k, search_type="hybrid", content_type_filter=content_type)
        all_results.extend(results)
    
    # Sort by score and return top k
    all_results.sort(key=lambda x: x['score'], reverse=True)
    return all_results[:k]


if __name__ == "__main__":
    
    queries = [
        "What datasets were used to evaluate the Transformer in the Attention Is All You Need paper?"
    ]
    
    for query in queries:
        print("\n" + "="*80)
        print(f"🔎 Query: {query}")
        print("="*80)
        
        # Process query to determine content types
        processed_query, content_types = enhanced_query_processing(query)
        
        # Search with content type awareness
        if content_types:
            results = search_with_content_types(processed_query, content_types, k=5)
            print(f"\n--- Results (Content Types: {content_types}) ---")
        else:
            results = search_faiss_index(processed_query, k=5, search_type="hybrid")
            print("\n--- Hybrid Results ---")
        
        for i, r in enumerate(results[:3], 1):
            content_type = r['metadata'].get('content_type', 'unknown')
            print(f"[{i}] Score: {r['score']:.4f} | Type: {content_type}")
            print(f"    {r['content'][:150]}...")
            if r['metadata'].get('caption'):
                print(f"    Caption: {r['metadata']['caption'][:100]}...")
            print()