import re
import requests
import json
import csv
import time
import datetime

def extract_bvid(url):
    """
    从 B 站视频链接中提取 BVID。
    支持各种携带参数的复杂 URL，如 https://www.bilibili.com/video/BV1Zfc9zvEEb/?spm_id_from=...
    """
    match = re.search(r'(BV[1-9A-HJ-NP-Za-km-z]{10})', url)
    return match.group(1) if match else None

def get_aid(bvid):
    """
    通过 BVID 获取视频的 AID (OID)。
    B站的评论接口一般需要用到 OID（也就是 AID）。
    """
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
    }
    url = f"https://api.bilibili.com/x/web-interface/view?bvid={bvid}"
    try:
        res = requests.get(url, headers=headers, timeout=10)
        res.raise_for_status()
        data = res.json()
        if data['code'] == 0:
            return data['data']['aid'], data['data']['title']
        else:
            print(f"获取视频信息失败，API 返回错误: {data['message']}")
    except Exception as e:
        print(f"请求请求视频信息异常: {e}")
    return None, None

def fetch_comments(aid, max_count=1000):
    """
    分页获取视频评论，直到达到 max_count 数量或者抓取完所有评论。
    """
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Referer': 'https://www.bilibili.com/'
    }
    
    comments = []
    next_cursor = 0
    page = 1
    
    print("-" * 40)
    while len(comments) < max_count:
        print(f"正在抓取第 {page} 页评论，当前已获取 {len(comments)} 条...")
        params = {
            'type': 1,           # 视频类型
            'oid': aid,          # 视频 AID
            'mode': 3,           # 排序模式：3代表按热度，2代表按时间
            'next': next_cursor, # 分页游标
            'ps': 20             # 每页数量
        }
        
        try:
            res = requests.get("https://api.bilibili.com/x/v2/reply/main", params=params, headers=headers, timeout=10)
            res.raise_for_status()
            data = res.json()
            
            if data['code'] != 0:
                print(f"评论接口返回错误: {data['message']}")
                # 有些时候可能是封控限制，跳出循环导出已获取的部分
                break
                
            replies = data['data'].get('replies', [])
            if not replies:
                print("没有更多评论了。")
                break
                
            for reply in replies:
                if len(comments) >= max_count:
                    break
                
                # 提取所需字段
                username = reply['member']['uname']
                # 将评论内容中的换行符替换为空格，以保证CSV格式规整
                message = reply['content']['message'].replace('\n', ' ')
                likes = reply['like']
                ctime = reply['ctime']
                time_str = datetime.datetime.fromtimestamp(ctime).strftime('%Y-%m-%d %H:%M:%S')
                
                comments.append({
                    'Username': username,
                    'Message': message,
                    'Likes': likes,
                    'Time': time_str
                })
                
            cursor_info = data['data'].get('cursor', {})
            is_end = cursor_info.get('is_end', True)
            next_cursor = cursor_info.get('next', 0)
            
            if is_end:
                print("已到达评论列表末尾。")
                break
                
            page += 1
            # 添加随机延时以防触发 B 站的反爬机制
            time.sleep(1.5)
            
        except requests.exceptions.Timeout:
            print("请求超时，正在重试...")
            time.sleep(3)
        except Exception as e:
            print(f"抓取评论出现异常: {e}")
            break
            
    print("-" * 40)
    return comments

def save_to_csv(comments, filename="comments.csv"):
    """
    将提取的评论数据保存为 CSV 文件。采用 utf-8-sig 编码避免 Windows Excel 乱码。
    """
    if not comments:
        print("未抓取到任何评论，放弃保存。")
        return
        
    keys = comments[0].keys()
    try:
        with open(filename, 'w', encoding='utf-8-sig', newline='') as f:
            dict_writer = csv.DictWriter(f, fieldnames=keys)
            dict_writer.writeheader()
            dict_writer.writerows(comments)
        print(f"成功将 {len(comments)} 条评论保存到文件: {filename}")
    except Exception as e:
        print(f"保存 CSV 文件时出错: {e}")

if __name__ == "__main__":
    import sys
    
    print("=== B站视频评论抓取工具 ===")
    
    # 允许通过命令行参数直接传入 URL
    if len(sys.argv) > 1:
        url = sys.argv[1]
        print(f"已接收视频链接: {url}")
    else:
        url = input("请输入B站视频链接 (例如 https://www.bilibili.com/video/BV1...):\n> ").strip()
        
    bvid = extract_bvid(url)
    
    if not bvid:
        print("错误：无法从链接中提取到有效的 BVID，请检查输入的链接格式。")
    else:
        print(f"成功提取 BVID: {bvid}")
        aid, title = get_aid(bvid)
        
        if aid:
            print(f"成功获取视频 AID: {aid}, 标题: {title}")
            comments = fetch_comments(aid, max_count=1000)
            save_to_csv(comments)
        else:
            print("错误：获取视频 AID 失败，可能视频不存在、链接有误或网络问题。")
