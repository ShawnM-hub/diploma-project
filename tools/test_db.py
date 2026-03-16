import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import analyze_video
from src.db import get_comments_by_aid
from bilibili_comments import extract_bvid, get_aid

TEST_URL = "https://www.bilibili.com/video/BV1G24y1e7qR/"

def test_db_integration():
    print(f"Testing URL: {TEST_URL}")
    bvid = extract_bvid(TEST_URL)
    aid = get_aid(bvid)
    print(f"Extracted AID: {aid}")
    
    # 运行原本由 Gradio 触发的分析流程，限制 20 条进行快速验证
    print("Running analyze_video...")
    html_wordcloud, html_trend, html_pie, df_risk, gr_update_visible, success_btn = analyze_video(TEST_URL, max_comments=20)
    
    print("\n--- Testing Database Storage ---")
    comments_in_db = get_comments_by_aid(aid)
    print(f"Found {len(comments_in_db)} comments in the database for AID {aid}.")
    
    if len(comments_in_db) > 0:
        print("Sample comment from DB:")
        sample = comments_in_db[0]
        for k, v in sample.items():
            print(f"  {k}: {v}")
        print("\nDB Integration Test: SUCCESS!")
    else:
        print("\nDB Integration Test: FAILED! No records found.")

if __name__ == "__main__":
    test_db_integration()
