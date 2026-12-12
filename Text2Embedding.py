import json
import os
import sqlite3
import pickle
import numpy as np
from openai import OpenAI

def get_config():
    with open("static/config.json", "r") as f:
        config = json.load(f)
    return config

def get_text_db_connection():
    config = get_config()
    conn = sqlite3.connect(f"static/data/{config['Text_DB_Name']}")
    conn.row_factory = sqlite3.Row
    return conn

def get_embedding_db_connection():
    config = get_config()
    conn = sqlite3.connect(f"static/data/{config['Embedding_DB_Name']}")
    conn.row_factory = sqlite3.Row
    return conn

def text_to_embedding(api_key, text):
    """
    Call OpenAI's text embedding API to convert text into vector embeddings
    :param api_key: OpenAI API key
    :param text: Text to be converted
    :return: Text embedding vector
    """
    # Create OpenAI client
    client = OpenAI(api_key=api_key)
    
    # Call OpenAI's embedding API
    response = client.embeddings.create(
        model="text-embedding-ada-002",  # Use OpenAI's recommended embedding model
        input=text
    )
    
    # Return the generated embedding vector
    return response.data[0].embedding

def ensure_embedding_table():
    """Ensure that the table for storing vector embeddings exists in the database"""
    conn = get_embedding_db_connection()
    cursor = conn.cursor()
    
    # Check if the embedding table exists
    # sqlite_master元数据表
    # WHERE type='table' AND name='image_embeddings'查找表是否存在表image_embeddings这个表
    cursor.execute("""SELECT name FROM sqlite_master 
                    WHERE type='table' AND name='image_embeddings'""")
    table_exists = cursor.fetchone()
    
    if not table_exists:
        # Create table for storing vector embeddings
        cursor.execute('''
        CREATE TABLE image_embeddings (
            id INTEGER PRIMARY KEY,
            image_id INTEGER NOT NULL,
            embedding BLOB NOT NULL
        )
        ''')
        conn.commit()
    
    conn.close()

def generate_and_store_embeddings(api_key):
    """
    Generate and store vector embeddings for all image descriptions in the database
    :param api_key: OpenAI API key
    """
    # Ensure embedding table exists
    ensure_embedding_table()
    
    # Get image descriptions from text database
    text_conn = get_text_db_connection()
    text_cursor = text_conn.cursor()
    
    # Get all image descriptions
    text_cursor.execute('SELECT id, image_desc FROM image_descriptions')
    rows = text_cursor.fetchall()
    
    if not rows:
        text_conn.close()
        return
    
    # Connect to vector database
    emb_conn = get_embedding_db_connection()
    emb_cursor = emb_conn.cursor()
    
    # Check which images already have vector embeddings
    emb_cursor.execute('SELECT image_id FROM image_embeddings')
    existing_ids = set(row['image_id'] for row in emb_cursor.fetchall())   # 查询已插入的 image_id，放入 existing_ids，用于后续跳过已处理记录。
    
    # Generate and store embeddings for images that don't have them
    count = 0
    for row in rows:
        if row['id'] not in existing_ids:
            # Generate vector embedding
            embedding = text_to_embedding(api_key, row['image_desc'])
            
            # Serialize vector to binary
            # 将 Python 对象（如 list、numpy 数组）转换为可存入数据库的二进制格式
            embedding_blob = pickle.dumps(embedding)
            
            # Store in database
            emb_cursor.execute('INSERT INTO image_embeddings (image_id, embedding) VALUES (?, ?)',
                          (row['id'], embedding_blob))
            count += 1
            if count % 10 == 0:
                print(f"Processed {count} records")
                emb_conn.commit()
    
    emb_conn.commit()
    text_conn.close()
    emb_conn.close()
    print(f"Total processed {count} records")
    print("Vector embedding generation completed")
    
def get_embedding_from_db(image_id):
    """
    Get vector embedding for an image from the database
    :param image_id: Image ID
    :return: Vector embedding or None
    """
    conn = get_embedding_db_connection()
    cursor = conn.cursor()
    
    cursor.execute('SELECT embedding FROM image_embeddings WHERE image_id = ?', (image_id,))
    row = cursor.fetchone()
    
    if row:
        # Deserialize binary data to vector
        embedding = pickle.loads(row['embedding'])
        conn.close()
        return embedding
    
    conn.close()
    return None

if __name__ == "__main__":
    config = get_config()
    api_key = config["OPENAI_API_KEY"]
    generate_and_store_embeddings(api_key)