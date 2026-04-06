import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data.db")

def init_db():
    """数据库存储逻辑"""
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS comments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                aid TEXT NOT NULL,
                username TEXT NOT NULL,
                message TEXT NOT NULL,
                likes INTEGER DEFAULT 0,
                comment_time TEXT NOT NULL,
                sentiment_label TEXT NOT NULL,
                confidence REAL NOT NULL,
                UNIQUE(aid, username, message)
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS video_meta (
                aid TEXT PRIMARY KEY,
                title TEXT NOT NULL
            )
        """)
        conn.commit()
    # 数据库迁移逻辑：处理唯一索引变更
    _migrate_unique_constraint()

def _migrate_unique_constraint():
    """迁移索引：将唯一约束从 (aid, username, comment_time) 变更为 (aid, username, message)"""
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        # 检查现有表结构是否需要迁移
        cursor.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='comments'")
        row = cursor.fetchone()
        if row is None:
            return
        create_sql = row[0]
        if 'UNIQUE(aid, username, message)' in create_sql:
            return  # 已经是最新的索引
        if 'UNIQUE(aid, username, comment_time)' not in create_sql:
            return  # 不需要处理

        print("[Migration] 正在迁移索引： (aid, username, comment_time) -> (aid, username, message)...")
        cursor.execute("ALTER TABLE comments RENAME TO comments_old")
        cursor.execute("""
            CREATE TABLE comments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                aid TEXT NOT NULL,
                username TEXT NOT NULL,
                message TEXT NOT NULL,
                likes INTEGER DEFAULT 0,
                comment_time TEXT NOT NULL,
                sentiment_label TEXT NOT NULL,
                confidence REAL NOT NULL,
                UNIQUE(aid, username, message)
            )
        """)
        cursor.execute("""
            INSERT OR IGNORE INTO comments (aid, username, message, likes, comment_time, sentiment_label, confidence)
            SELECT aid, username, message, likes, comment_time, sentiment_label, confidence FROM comments_old
        """)
        cursor.execute("DROP TABLE comments_old")
        conn.commit()
        print("[Migration] 迁移完成")

def save_comments(aid, comments, sentiments, confidences, labels_map):
    """??????????????????????????????????????"""
    if not comments:
        return
        
    records = []
    for c, s, probs in zip(comments, sentiments, confidences):
        label_name = labels_map.get(s, str(s))
        score = float(max(probs))
        records.append((
            str(aid),
            c.get('Username', ''),
            c.get('Message', ''),
            c.get('Likes', 0),
            c.get('Time', ''),
            label_name,
            score
        ))

    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.executemany("""
            INSERT OR IGNORE INTO comments 
            (aid, username, message, likes, comment_time, sentiment_label, confidence)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, records)
        conn.commit()

def save_video_meta(aid, title):
    """保存视频标题映射"""
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT OR REPLACE INTO video_meta (aid, title) VALUES (?, ?)
        """, (str(aid), str(title)))
        conn.commit()

def get_comments_by_aid(aid):
    """根据视频 AID 获取对应的所有评论记录"""
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("""
            SELECT * FROM comments WHERE aid = ?
        """, (str(aid),))
        rows = cursor.fetchall()
        
    return [dict(row) for row in rows]

def list_analyzed_videos(limit=50):
    """从数据库中列出已分析过的 AID 列表（去重并统计数量）"""
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("""
            SELECT c.aid, COUNT(c.id) AS comment_count, MAX(c.comment_time) AS latest_comment_time, 
                   MAX(c.id) AS latest_id, v.title
            FROM comments c
            LEFT JOIN video_meta v ON c.aid = v.aid
            GROUP BY c.aid
            ORDER BY latest_id DESC
            LIMIT ?
        """, (int(limit),))
        rows = cursor.fetchall()

    return [dict(row) for row in rows]

def delete_video_comments(aid):
    """????????????????????"""
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM comments WHERE aid = ?", (str(aid),))
        deleted = cursor.rowcount
        conn.commit()
    return deleted

def clear_all_comments():
    """??? comments ???????????"""
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM comments")
        deleted = cursor.rowcount
        conn.commit()
    return deleted