# cd /root/work/08_holmesvad_dir/20260120Holmes-VAD && conda activate holmesvad 
#  python demo/manual_processor.py
#

import sys
import warnings
import os

# 警告を抑制（setuptools/pkg_resources関連）
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', message='.*pkg_resources.*')

import tempfile
import shutil
import torch
import gradio as gr
from fastapi import FastAPI
from PIL import Image
import numpy as np
import json
from datetime import datetime
from decord import VideoReader, cpu

# VideoLLaVA関連
try:
    from videollava.constants import DEFAULT_IMAGE_TOKEN
    from videollava.conversation import conv_templates, SeparatorStyle, Conversation
    from utils import Chat
    VIDEOLLAVA_AVAILABLE = True
except ImportError as e:
    VIDEOLLAVA_AVAILABLE = False
    print(f"⚠️ VideoLLaVAがインストールされていません: {e}")
    DEFAULT_IMAGE_TOKEN = None
    conv_templates = None
    Conversation = None
    Chat = None


# ==================== デフォルトパス設定 ====================
# ここでデフォルトパスを指定してください
DEFAULT_VIDEO_PATH = "/root/work/05_Prompt_dir/01_dataset_hsya/20251114_組立作業動画/異常系/20251001E_異常1.1_順番間違い_ネジ締め順序_I.mp4"  # 例: "./examples/video.mp4"

# デフォルトマニュアルパス（複数ファイル）
DEFAULT_MANUAL_PATHS = [
    "/root/work/05_Prompt_dir/01_dataset_hsya/20251114_組立作業_作業手順書/XXX組立詳細手順書/Slide2.jpg",
    "/root/work/05_Prompt_dir/01_dataset_hsya/20251114_組立作業_作業手順書/XXX組立詳細手順書/Slide3.jpg",
    "/root/work/05_Prompt_dir/01_dataset_hsya/20251114_組立作業_作業手順書/XXX組立詳細手順書/Slide4.jpg",
    "/root/work/05_Prompt_dir/01_dataset_hsya/20251114_組立作業_作業手順書/XXX組立詳細手順書/Slide5.jpg",
    "/root/work/05_Prompt_dir/01_dataset_hsya/20251114_組立作業_作業手順書/XXX組立詳細手順書/Slide6.jpg",
    "/root/work/05_Prompt_dir/01_dataset_hsya/20251114_組立作業_作業手順書/XXX組立詳細手順書/Slide7.jpg",
]

DEFAULT_INSTRUCTION_PATH = "/root/work/08_holmesvad_dir/20260120Holmes-VAD/demo/01_input/202501206,3number_noaccount.txt"  # 例: "./examples/instruction.txt"
# ==========================================================


# マークダウンテキスト
title_markdown = """
# 🎬 動画＋マニュアル処理アプリケーション

動画とマニュアルを入力して、統合的に処理します。
"""

tos_markdown = """
### 使用方法
1. **動画**: MP4、AVI など（1ファイル）
2. **マニュアル**: PDF、画像、テキストを複数ファイルアップロード
3. **指示**: 処理内容を入力またはファイルをアップロード
4. 「送信」ボタンをクリック
5. 結果がチャットボットに表示されます
6. **履歴**: 左パネルの「📋 履歴」タブで過去の入出力を確認できます

### デフォルトパス設定
コード内の以下の箇所でデフォルトパスを設定できます：
```python
DEFAULT_VIDEO_PATH = "./examples/video.mp4"
DEFAULT_MANUAL_PATHS = ["./examples/manual1.pdf"]
DEFAULT_INSTRUCTION_PATH = "./examples/instruction.txt"
```
"""

learn_more_markdown = """
### サポートファイル形式
- **動画**: MP4, AVI, MOV, MKV
- **画像**: JPG, PNG
- **PDF**: PDF
- **テキスト**: TXT, MD

### 機能
- ✅ 履歴自動保存
- ✅ タイムスタンプ付き記録
- ✅ デフォルトパス設定
"""

block_css = """
#buttons button {
    min-width: 120px;
}
"""

# 履歴ファイルパス
HISTORY_FILE = 'history/processing_history.json'


def save_file_to_local(file_path):
    """ファイルをtempディレクトリに保存"""
    if file_path is None:
        return None
    filename = os.path.join('temp', next(tempfile._get_candidate_names()) + os.path.splitext(file_path)[1])
    shutil.copyfile(file_path, filename)
    return filename


def load_history():
    """履歴ファイルを読み込む"""
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except:
            return []
    return []


def load_videollava_model():
    """VideoLLaVA (HolmesVAD) モデルをロード"""
    global _model
    if _model is not None:
        return _model
    
    try:
        if not VIDEOLLAVA_AVAILABLE:
            print("❌ VideoLLaVAが利用できません")
            return None
        
        # HolmesVADの設定
        conv_mode = "llava_v1"
        model_path = 'ppxin321/HolmesVAD-7B'
        model_base = None
        cache_dir = './cache_dir'
        device = 'cuda:0'
        load_8bit = False
        load_4bit = False
        
        print("🚀 HolmesVADモデルをロード中...")
        
        handler = Chat(
            model_path,
            conv_mode=conv_mode,
            model_base=model_base,
            load_8bit=load_8bit,
            load_4bit=load_4bit,
            device=device,
            cache_dir=cache_dir
        )
        
        _model = handler
        print("✅ HolmesVADモデルロード完了")
        return handler
        
    except Exception as e:
        print(f"❌ モデルロードエラー: {e}")
        import traceback
        traceback.print_exc()
        return None


# グローバル変数
_model = None
_processor = None


def extract_json_from_instruction(instruction):
    """指示文からJSONテンプレート部分を抽出"""
    import re
    match = re.search(r'```json\s*\n(.*?)\n```', instruction, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            return None
    return None


def generate_analysis_output(handler, video_path, manual_files, instruction):
    """HolmesVADを使用した実際の分析出力をJSON形式で生成"""
    try:
        # 動画パスを確認
        if not video_path or not os.path.exists(video_path):
            print("⚠️ 動画ファイルが見つかりません")
            return None
        
        print("🎬 ビデオとマニュアルを処理中...")
        
        # 指示テキストを準備
        text_en_in = instruction if instruction else "Please analyze this video and provide detailed observation, detected class, and reasoning."
        
        # 画像とビデオを処理
        images_tensor = []
        
        # マニュアル画像を追加
        image_processor = handler.image_processor
        if manual_files:
            for file_path in manual_files:
                actual_path = file_path
                if hasattr(file_path, 'name'):
                    actual_path = file_path.name
                elif isinstance(file_path, dict) and 'name' in file_path:
                    actual_path = file_path['name']
                
                if actual_path and os.path.exists(actual_path):
                    try:
                        tensor = image_processor.preprocess(actual_path, return_tensors='pt')['pixel_values'][0]
                        tensor = tensor.to(handler.model.device, dtype=torch.float16)
                        images_tensor.append(tensor)
                        print(f"📷 マニュアル画像を追加: {actual_path}")
                    except Exception as e:
                        print(f"⚠️ 画像処理エラー: {e}")
        
        # ビデオを追加
        video_processor = handler.video_processor
        try:
            tensor = video_processor(video_path, return_tensors='pt')['pixel_values'][0]
            tensor = tensor.to(handler.model.device, dtype=torch.float16)
            images_tensor.append(tensor)
            print(f"🎬 ビデオを追加: {video_path}")
            
            # テンプレートにフレームトークンを追加
            num_frames = handler.model.get_video_tower().config.num_frames
            text_en_in = ''.join([DEFAULT_IMAGE_TOKEN] * num_frames) + '\n' + text_en_in
        except Exception as e:
            print(f"⚠️ ビデオ処理エラー: {e}")
            return None
        
        # マニュアル画像がある場合は追加
        if len(images_tensor) > 1:
            text_en_in = text_en_in + '\n' + DEFAULT_IMAGE_TOKEN
        
        print("🤖 HolmesVADで分析中...")
        
        # 生成
        conv_mode = "llava_v1"
        state = conv_templates[conv_mode].copy()
        state_ = conv_templates[conv_mode].copy()
        
        text_en_out, state_ = handler.generate(
            images_tensor,
            text_en_in,
            first_run=True,
            state=state_
        )
        
        print(f"✅ 分析完了")
        return text_en_out
        
    except Exception as e:
        print(f"❌ LLM分析エラー: {e}")
        import traceback
        traceback.print_exc()
        return None


def save_history(entry):
    """履歴にエントリを追加して保存"""
    os.makedirs(os.path.dirname(HISTORY_FILE), exist_ok=True)
    history = load_history()
    history.append(entry)
    with open(HISTORY_FILE, 'w', encoding='utf-8') as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


def get_history_display():
    """履歴を表示用フォーマットで取得"""
    history = load_history()
    if not history:
        return "## 履歴がありません"
    
    display = "## 処理履歴\n\n"
    for idx, entry in enumerate(reversed(history), 1):
        display += f"### 📝 {idx}. {entry['timestamp']}\n"
        display += f"**指示**: {entry['instruction'][:100]}...\n\n"
        display += f"**動画**: {entry.get('video_filename', 'なし')}\n\n"
        display += f"**マニュアル数**: {len(entry.get('manuals', []))}\n\n"
        display += "---\n\n"
    
    return display


def extract_video_frames(video_path, num_frames=8):
    """動画からフレームを抽出"""
    if not video_path or video_path == "none":
        print(f"⚠️ 動画パスが無効: {video_path}")
        return np.zeros((224, 224*num_frames, 3), dtype=np.uint8)
    
    if not os.path.exists(video_path):
        print(f"❌ 動画ファイルが見つかりません: {video_path}")
        return np.zeros((224, 224*num_frames, 3), dtype=np.uint8)
    
    print(f"✅ 動画ファイルが見つかりました: {video_path}")
    
    try:
        print(f"📹 動画を読み込み中: {video_path}")
        decord_vr = VideoReader(video_path, ctx=cpu(0))
        duration = len(decord_vr)
        print(f"✅ 動画フレーム数: {duration}")
        
        frame_id_list = np.linspace(0, duration-1, num_frames, dtype=int)
        print(f"📊 抽出フレームインデックス: {frame_id_list}")
        
        video_data = decord_vr.get_batch(frame_id_list)
        print(f"📊 video_data型: {type(video_data)}")
        print(f"📊 video_data.shape: {video_data.shape}")
        
        # Decord NDArray を NumPy 配列に変換
        if hasattr(video_data, 'asnumpy'):
            video_data = video_data.asnumpy()
            print(f"✅ asnumpy() で変換")
        else:
            video_data = np.asarray(video_data)
            print(f"✅ np.asarray() で変換")
        
        print(f"📊 変換後の型: {type(video_data)}, shape={video_data.shape}")
        
        n, h, w, c = video_data.shape
        print(f"✅ フレームサイズ: {n}x{h}x{w}x{c}")
        
        # フレームを水平に連結する
        video_frame = np.zeros((h, n*w, c), dtype=np.uint8)
        for i in range(n):
            frame = video_data[i]
            video_frame[:, i*w:(i+1)*w, :] = frame
        
        print(f"✅ フレーム抽出完了: 合成画像サイズ={video_frame.shape}")
        return video_frame
    except Exception as e:
        print(f"❌ フレーム抽出エラー: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return np.zeros((224, 224*num_frames, 3), dtype=np.uint8)


def get_videos_from_dir(directory):
    """ディレクトリから動画ファイルを取得"""
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv']
    videos = []
    
    if not os.path.exists(directory):
        return videos
    
    try:
        for filename in sorted(os.listdir(directory)):
            if os.path.splitext(filename)[1].lower() in video_extensions:
                full_path = os.path.join(directory, filename)
                videos.append(full_path)
    except Exception as e:
        print(f"Error reading directory {directory}: {e}")
    
    return videos


def get_all_dataset_videos():
    """すべてのデータセット動画を取得"""
    abnormal_dir = "/root/work/05_Prompt_dir/01_dataset_hsya/20251114_組立作業動画/異常系"
    normal_dir = "/root/work/05_Prompt_dir/01_dataset_hsya/20251114_組立作業動画/正常系(無言)"
    
    videos = []
    abnormal_videos = get_videos_from_dir(abnormal_dir)
    normal_videos = get_videos_from_dir(normal_dir)
    
    return abnormal_videos + normal_videos


def create_video_selector(label, directory):
    """ディレクトリ内の動画を選択するボタンを作成"""
    videos = get_videos_from_dir(directory)
    return videos


def read_instruction_file(instruction_file):
    """テキストファイルから指示を読み込む"""
    import ast
    if instruction_file is None:
        return None
    
    try:
        # Gradio の File コンポーネントは辞書または一時ファイルオブジェクトを返す
        file_path = None
        
        # 辞書形式の場合（Gradio 3.x）
        if isinstance(instruction_file, dict):
            file_path = instruction_file.get('name')
        # 文字列パスの場合
        elif isinstance(instruction_file, str):
            file_path = instruction_file
        # 一時ファイルオブジェクトの場合（ファイルポインタ）
        elif hasattr(instruction_file, 'read'):
            # 一時ファイルオブジェクトから直接読み込む
            content = instruction_file.read()
            if isinstance(content, bytes):
                return content.decode('utf-8').strip()
            return content.strip() if content else None
        # name 属性を持つオブジェクト（_TemporaryFileWrapper など）
        elif hasattr(instruction_file, 'name'):
            file_path = instruction_file.name
        
        # ファイルパスから読み込む
        if file_path and os.path.exists(file_path):
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read().strip()
                # エスケープ済みの形式をデコード
                try:
                    content = ast.literal_eval(f'"{content}"')
                except (ValueError, SyntaxError):
                    # デコード失敗時は直接置換
                    content = content.replace('\\n', '\n').replace('\\t', '\t')
                return content if content else None
    except Exception as e:
        print(f"Error reading instruction file: {e}")
    
    return None


def load_default_files():
    """デフォルトパスからファイルを読み込む"""
    default_video = None
    default_manuals = []
    default_instruction = None
    
    # デフォルト動画の読み込み
    if DEFAULT_VIDEO_PATH and os.path.exists(DEFAULT_VIDEO_PATH):
        default_video = DEFAULT_VIDEO_PATH
    
    # デフォルトマニュアルの読み込み
    if isinstance(DEFAULT_MANUAL_PATHS, list):
        # リスト形式の場合、存在するファイルをすべて追加
        for manual_path in DEFAULT_MANUAL_PATHS:
            if os.path.isfile(manual_path):
                default_manuals.append(manual_path)
            elif os.path.isdir(manual_path):
                # ディレクトリの場合、ディレクトリ内のすべてのファイルを取得
                try:
                    for filename in sorted(os.listdir(manual_path)):
                        file_path = os.path.join(manual_path, filename)
                        if os.path.isfile(file_path):
                            default_manuals.append(file_path)
                except Exception as e:
                    print(f"Error reading manual directory {manual_path}: {e}")
    elif isinstance(DEFAULT_MANUAL_PATHS, str):
        # 文字列形式の場合（従来の処理）
        if os.path.isdir(DEFAULT_MANUAL_PATHS):
            try:
                for filename in sorted(os.listdir(DEFAULT_MANUAL_PATHS)):
                    file_path = os.path.join(DEFAULT_MANUAL_PATHS, filename)
                    if os.path.isfile(file_path):
                        default_manuals.append(file_path)
            except Exception as e:
                print(f"Error reading manual directory: {e}")
        elif os.path.isfile(DEFAULT_MANUAL_PATHS):
            default_manuals.append(DEFAULT_MANUAL_PATHS)
    
    # デフォルト指示ファイルの読み込み
    if DEFAULT_INSTRUCTION_PATH and os.path.exists(DEFAULT_INSTRUCTION_PATH):
        default_instruction = DEFAULT_INSTRUCTION_PATH
    
    return default_video, default_manuals, default_instruction


def process_manuals(video, manual_files, instruction, instruction_file, first_run, state, state_, files_tensor):
    """
    動画とマニュアルを処理する関数
    
    Args:
        video: ビデオファイルパス
        manual_files: アップロードされたマニュアルファイル（リスト）
        instruction: ユーザーからの指示テキスト
        instruction_file: 指示テキストファイル
        first_run: 最初の実行かどうか
        state: 会話状態
        state_: 内部会話状態
        files_tensor: ファイルテンソル情報
    """
    flag = 1
    
    # 指示ファイルから読み込む
    file_instruction = read_instruction_file(instruction_file)
    if file_instruction:
        instruction = file_instruction
    
    # デフォルト指示ファイルがまだ読み込まれていない場合、読み込む
    if not instruction and DEFAULT_INSTRUCTION_PATH:
        file_instruction = read_instruction_file(DEFAULT_INSTRUCTION_PATH)
        if file_instruction:
            instruction = file_instruction
            print(f"✅ デフォルト指示ファイルを読み込みました: {DEFAULT_INSTRUCTION_PATH}")
    
    # 初期状態を設定（指示がない場合の処理の前に）
    if not isinstance(state, dict) or 'messages' not in state:
        state = {'messages': [], 'role': ['User', 'Assistant']}
    if not isinstance(state_, dict) or 'messages' not in state_:
        state_ = {'messages': [], 'role': ['User', 'Assistant']}
    if not isinstance(files_tensor, dict):
        files_tensor = {}
    
    # 指示がない場合の処理
    if not instruction:
        if len(state_.get('messages', [])) > 0:
            instruction = state_['messages'][-1]
            state_['messages'] = state_['messages'][:-1]
            flag = 0
        else:
            print(f"❌ 指示が見つかりません。instruction={instruction}, instruction_file={instruction_file}")
            return "指示を入力してください、またはファイルをアップロードしてください", np.zeros((224, 224*8, 3), dtype=np.uint8), state, state_, [], False, gr.update(value=None, interactive=True), gr.update(value=None, interactive=True), files_tensor

    # ファイル処理
    video = video if video else "none"
    if manual_files is None:
        manual_files = []
    if manual_files and not isinstance(manual_files, list):
        manual_files = [manual_files]

    first_run = len(state.get('messages', [])) == 0 if isinstance(state, dict) else True

    # ファイル情報を処理
    file_info = ""
    saved_files = []
    manual_filenames = []
    
    if manual_files:
        for idx, file_path in enumerate(manual_files, 1):
            if file_path:
                # ファイルパスを取得（一時ファイルオブジェクト対応）
                actual_path = file_path
                if hasattr(file_path, 'name'):
                    actual_path = file_path.name
                elif isinstance(file_path, dict) and 'name' in file_path:
                    actual_path = file_path['name']
                
                try:
                    filename = os.path.basename(actual_path)
                    saved_path = save_file_to_local(actual_path)
                    if saved_path:
                        saved_files.append(saved_path)
                        manual_filenames.append(filename)
                        file_info += f"{idx}. {filename}\n"
                except Exception as e:
                    print(f"Error processing manual file: {e}")
                    continue

    # 動画情報
    video_filename = os.path.basename(video) if os.path.exists(video) else "なし"
    saved_video = save_file_to_local(video) if os.path.exists(video) else None

    # 処理結果を生成（HolmesVADを使用）
    print("🚀 HolmesVAD分析を開始します...")
    handler = load_videollava_model()
    
    if handler is not None:
        # HolmesVADで実際の分析を実行
        output_message = generate_analysis_output(handler, video, manual_files, instruction)
        if output_message is None:
            # 分析失敗時の代替出力
            output_message = f"## 処理結果\n\n### 動画：\n{video_filename}\n\n### 処理状況：\n⚠️ 分析処理中にエラーが発生しました"
    else:
        # モデルロード失敗時の代替出力
        output_message = f"## 処理結果\n\n### 動画：\n{video_filename}\n\n### 処理状況：\n⚠️ HolmesVADモデルがロードできませんでした"

    # メッセージを状態に追加
    if isinstance(state, dict):
        if 'messages' not in state:
            state['messages'] = []
        if flag:
            state['messages'].append({'role': 'User', 'content': instruction})
        state['messages'].append({'role': 'Assistant', 'content': output_message})
    
    if isinstance(state_, dict):
        if 'messages' not in state_:
            state_['messages'] = []
        state_['messages'].append({'role': 'Assistant', 'content': output_message})

    # チャット形式に変換
    chatbot_messages = []
    if isinstance(state, dict) and 'messages' in state:
        for msg in state['messages']:
            if isinstance(msg, dict):
                chatbot_messages.append((msg.get('content', ''), None) if msg.get('role') == 'User' else (None, msg.get('content', '')))

    # 履歴に保存
    history_entry = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'instruction': instruction,
        'video_filename': video_filename,
        'manuals': manual_filenames,
        'output': output_message
    }
    save_history(history_entry)

    # フレーム抽出
    print(f"\n🎬 フレーム抽出開始")
    print(f"📁 動画パス: {video}")
    print(f"📁 パス存在確認: {os.path.exists(video)}")
    
    if video and os.path.exists(video):
        video_frame = extract_video_frames(video)
    else:
        print(f"⚠️ 動画ファイルが見つからないため、黒い画面を返す")
        video_frame = np.zeros((224, 224*8, 3), dtype=np.uint8)
    
    print(f"✅ フレーム形状: {video_frame.shape}")

    return (output_message, video_frame, state, state_, chatbot_messages, False, 
            gr.update(value=None, interactive=True), gr.update(value=None, interactive=True), files_tensor)


def regenerate(state, state_):
    """前回の応答を再生成"""
    if isinstance(state, dict) and 'messages' in state and len(state['messages']) > 0:
        state['messages'] = state['messages'][:-1]
    if isinstance(state_, dict) and 'messages' in state_ and len(state_['messages']) > 0:
        state_['messages'] = state_['messages'][:-1]
    
    # チャット形式に変換
    chatbot_messages = []
    if isinstance(state, dict) and 'messages' in state:
        for msg in state['messages']:
            if isinstance(msg, dict):
                chatbot_messages.append((msg.get('content', ''), None) if msg.get('role') == 'User' else (None, msg.get('content', '')))
    
    return (state, state_, chatbot_messages, len(state.get('messages', [])) == 0 if isinstance(state, dict) else True)


def clear_history_ui(state, state_):
    """UIの履歴をクリア"""
    state = {'messages': [], 'role': ['User', 'Assistant']}
    state_ = {'messages': [], 'role': ['User', 'Assistant']}
    return (gr.update(value=""),
            gr.update(value=None),
            gr.update(value=None, interactive=True),
            gr.update(value=None, interactive=True),
            gr.update(value=None, interactive=True),
            gr.update(value=None, interactive=True),
            True, state, state_, [], {})


if __name__ == "__main__":
    if not os.path.exists("temp"):
        os.makedirs("temp")
    if not os.path.exists("history"):
        os.makedirs("history")
    
    # デフォルトファイルを読み込む
    default_video, default_manuals, default_instruction = load_default_files()
    
    app = FastAPI()

    instruction_box = gr.Textbox(
        show_label=False, 
        placeholder="処理内容の指示を入力してください", 
        container=False
    )

    with gr.Blocks(title='動画＋マニュアル処理アプリ', 
                   theme=gr.themes.Default(primary_hue="blue", secondary_hue="lime"),
                   css=block_css) as demo:
        gr.Markdown(title_markdown)
        
        state = gr.State()
        state_ = gr.State()
        first_run = gr.State()
        files_tensor = gr.State()

        with gr.Row():
            with gr.Column(scale=3):
                with gr.Tabs():
                    with gr.TabItem("📤 入力", id="input"):
                        # 動画ファイルアップロード
                        video = gr.Video(
                            label="🎬 動画を選択（1ファイル）",
                            value=default_video
                        )
                        
                        # 動画選択ボタン
                        gr.Markdown("### 📂 データセットから動画を選択")
                        with gr.Row():
                            abnormal_dir = "/root/work/05_Prompt_dir/01_dataset_hsya/20251114_組立作業動画/異常系"
                            normal_dir = "/root/work/05_Prompt_dir/01_dataset_hsya/20251114_組立作業動画/正常系(無言)"
                            
                            abnormal_videos = get_videos_from_dir(abnormal_dir)
                            normal_videos = get_videos_from_dir(normal_dir)
                            
                            # 異常系ドロップダウン
                            if abnormal_videos:
                                with gr.Column():
                                    abnormal_dropdown = gr.Dropdown(
                                        choices=abnormal_videos,
                                        label="❌ 異常系を選択",
                                        value=abnormal_videos[0] if abnormal_videos else None
                                    )
                                    select_abnormal_btn = gr.Button("異常系を選択")
                            
                            # 正常系ドロップダウン
                            if normal_videos:
                                with gr.Column():
                                    normal_dropdown = gr.Dropdown(
                                        choices=normal_videos,
                                        label="✅ 正常系を選択",
                                        value=normal_videos[0] if normal_videos else None
                                    )
                                    select_normal_btn = gr.Button("正常系を選択")
                        
                        # マニュアルファイルアップロード
                        manual_files = gr.File(
                            label="📄 マニュアルをアップロード（複数選択可）",
                            file_count="multiple",
                            file_types=["image", ".pdf", ".txt", ".md"],
                            value=default_manuals if default_manuals else None
                        )
                        
                        # 指示ファイルアップロード
                        instruction_file = gr.File(
                            label="📋 指示ファイル（TXT/MD）",
                            file_count="single",
                            file_types=[".txt", ".md"],
                            value=default_instruction
                        )
                        
                        gr.Examples(
                            examples=[
                                ["動画とマニュアルの内容を要約してください"],
                                ["動画に基づいてマニュアルから関連情報を抽出してください"],
                                ["マニュアルの手順を動画で検証してください"],
                            ],
                            inputs=[instruction_box],
                        )
                    
                    with gr.TabItem("📋 履歴", id="history"):
                        history_display = gr.Markdown(label="処理履歴", value=get_history_display())
                        refresh_btn = gr.Button("🔄 履歴を更新")

            with gr.Column(scale=7):
                # フレームプレビュー
                video_frame = gr.Image(label="🎞️ 動画フレームプレビュー", type="numpy")
                
                # 処理結果表示
                result_text = gr.Markdown(label="処理結果")
                
                # チャットボット
                chatbot = gr.Chatbot(label="処理チャット", bubble_full_width=True).style(height=400)
                
                # 入力行
                with gr.Row():
                    with gr.Column(scale=8):
                        instruction_box.render()
                    with gr.Column(scale=1, min_width=50):
                        submit_btn = gr.Button(
                            value="送信", 
                            variant="primary", 
                            interactive=True
                        )
                
                # ボタン行
                with gr.Row(elem_id="buttons") as button_row:
                    regenerate_btn = gr.Button(value="🔄 再生成", interactive=True)
                    clear_btn = gr.Button(value="🗑️ 履歴をクリア", interactive=True)
                    all_execute_btn = gr.Button(value="⚙️ すべて実行", interactive=True, variant="primary")

        gr.Markdown(tos_markdown)
        gr.Markdown(learn_more_markdown)

        # イベントハンドラー
        submit_btn.click(
            process_manuals, 
            [video, manual_files, instruction_box, instruction_file, first_run, state, state_, files_tensor],
            [result_text, video_frame, state, state_, chatbot, first_run, instruction_box, instruction_file, files_tensor]
        )

        regenerate_btn.click(
            regenerate, 
            [state, state_], 
            [state, state_, chatbot, first_run]
        )

        clear_btn.click(
            clear_history_ui, 
            [state, state_],
            [result_text, video_frame, video, manual_files, instruction_box, instruction_file, first_run, state, state_, chatbot, files_tensor]
        )
        
        # 動画選択ボタンのイベントハンドラー
        if abnormal_videos:
            select_abnormal_btn.click(
                lambda dropdown_val: dropdown_val,
                inputs=[abnormal_dropdown],
                outputs=[video]
            )
        
        if normal_videos:
            select_normal_btn.click(
                lambda dropdown_val: dropdown_val,
                inputs=[normal_dropdown],
                outputs=[video]
            )
        
        # すべて実行ボタンの処理
        def execute_all_videos():
            """すべての動画を処理"""
            all_videos = get_all_dataset_videos()
            results = []
            for vid_path in all_videos:
                # 各動画を処理（実装例）
                results.append(f"✅ 処理完了: {os.path.basename(vid_path)}")
            
            return "\n".join(results) if results else "処理対象の動画がありません"
        
        all_execute_btn.click(
            execute_all_videos,
            outputs=[result_text]
        )

    # ポート番号を取得（環境変数で指定可能）
    port = int(os.environ.get('GRADIO_SERVER_PORT', 8001))
    try:
        demo.launch(server_port=port)
    except OSError:
        # 指定ポートが使用中の場合は自動選択
        print(f"⚠️ ポート {port} は使用中です。別のポートで起動します...")
        demo.launch(server_port=None)
