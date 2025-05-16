import os
from typing import List
import pandas as pd
import argparse
from tqdm import tqdm
from glob import glob

from openai import OpenAI
import time
import datetime


from io import BytesIO
from PIL import Image
import base64

from loguru import logger
import csv
import json
"""
pwd=`pwd`
GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/datasets/MMMU/MMMU
cd MMMU
git lfs pull
python evaluate_mmmu.py -d ${pwd}/MMMU
"""

local_url_ip  = '0.0.0.0'
# local_url_ip  = '172.26.88.208'
local_url_port = 5000
local_url_dir = "/tmp/MMMU_images"

class MMMU_dataset:
    SUBJECTS = [
        "Accounting",
        "Agriculture",
        "Architecture_and_Engineering",
        "Art",
        "Art_Theory",
        "Basic_Medical_Science",
        "Biology",
        "Chemistry",
        "Clinical_Medicine",
        "Computer_Science",
        "Design",
        "Diagnostics_and_Laboratory_Medicine",
        "Economics",
        "Electronics",
        "Energy_and_Power",
        "Finance",
        "Geography",
        "History",
        "Literature",
        "Manage",
        "Marketing",
        "Materials",
        "Math",
        "Mechanical_Engineering",
        "Music",
        "Pharmacy",
        "Physics",
        "Psychology",
        "Public_Health",
        "Sociology",
    ]
    img_type = {
        'jpg': 'image/jpeg',
        'jpeg': 'image/jpeg',
        'png': 'image/png',
    }
    choices = ["A", "B", "C", "D", "E", "F", "G", "H", "I"]
    MMMU_path = "/home/share/models/MMMU"
    MMMU_img_path = "https://raw.githubusercontent.com/jiangw425/MMMU_images/main"
    few_shot = False
    save_score_path = None

    question_list = []
    answer_list = []
    result = []
    def __init__(self, model_name, path=None, few_shot=False, num_few_shot=5, save_score_path=None, QA_type=3,
                 img_content_type='base64', MMMU_img_path=None, debug=False, debug_img=None, auto_downscale=False, auto_ds_wh_thres=[1000, 1000]):
        self.model_name = model_name
        if path is not None:
            self.MMMU_path = path
        if MMMU_img_path is not None:
            self.MMMU_img_path = MMMU_img_path
        assert 0 <= QA_type < 4
        self.QA_type = QA_type
        logger.info(f"QA types: 0:single-choice(sc), 1:open, 2:sc+open, 3:all, selected: {QA_type}")
        self.img_content_type = img_content_type
        logger.info(f"Image content type: base64, http_url, http_local, selected: {img_content_type}")

        self.auto_downscale = auto_downscale
        self.auto_ds_wh_thres = auto_ds_wh_thres
        self.debug_img = debug_img
        self.debug = debug
        self.few_shot = few_shot
        self.num_few_shot = num_few_shot
        self.few_shot_prompt = None
        if save_score_path is not None:
            self.save_score_path = save_score_path
            if not os.path.exists(save_score_path):
                os.mkdir(save_score_path)
        
        self.sub_index = -1
        self.df_index = 0
        self.dev_df = None
        self.val_df = None
        # self.test_mode = 'val'
        self.res = {}

    def updateDF(self):
        if self.sub_index>=0:
            if self.val_df is None:
                print(self.save_score_path, self.score, self.sub_index, len(self.SUBJECTS))
                assert self.save_score_path and self.score
            elif self.df_index < self.val_df.shape[0]:
                return
            ### collect scores
            if len(self.score)>0:
                logger.error(f"Testing on MMMU {self.SUBJECTS[self.sub_index]} acc: {100.*sum(self.score)/len(self.score):.2f}")
            self.res[self.SUBJECTS[self.sub_index]] = self.score
            if self.save_score_path and self.answer_list:
                fname = f"{self.save_score_path}/{self.model_name}_MMMU_{self.SUBJECTS[self.sub_index]}.txt"
                with open(fname, "w") as f:
                    f.write(f"Testing on MMMU {self.SUBJECTS[self.sub_index]} acc: {100.*sum(self.score)/len(self.score):.2f}\n")
                    for i, s in enumerate(self.score):
                        tmp_question = self.question_list[i].replace('\n','')
                        tmp_res = self.result[i].replace('\n','')
                        f.write(f"{s} question={tmp_question} answer=({self.answer_list[i]}) pred=({tmp_res})\n")
        
        self.sub_index += 1
        if self.sub_index >= len(self.SUBJECTS):
            self.dev_df = None
            self.val_df = None
            return
        elif self.save_score_path:
            fname = f"{self.save_score_path}/{self.model_name}_MMMU_{self.SUBJECTS[self.sub_index]}.txt"
            if os.path.exists(fname):
                self.score = []
                with open(fname) as f:
                    isFirst = True
                    for line in f.readlines():
                        if isFirst:
                            isFirst = False
                            continue
                        self.score.append( int(line.strip().split()[0]) )
                logger.error(f"Read previous scores: {self.score}")
                self.updateDF()
        
        subject_name = self.SUBJECTS[self.sub_index]
        sub_dir = os.path.join(self.MMMU_path, subject_name)

        dev_file_path = sorted(glob(f"{sub_dir}/dev-*"))
        print(sub_dir)
        print(dev_file_path)
        # tst_file_path = sorted(glob(f"{sub_dir}/test-*"))
        val_file_path = sorted(glob(f"{sub_dir}/validation-*"))

        dev_dfs = [pd.read_parquet(p) for p in dev_file_path]
        # tst_dfs = [pd.read_parquet(p) for p in tst_file_path]
        val_dfs = [pd.read_parquet(p) for p in val_file_path]

        self.dev_df = pd.concat(dev_dfs, axis=0)
        # self.tst_df = pd.concat(tst_dfs, axis=0)
        self.val_df = pd.concat(val_dfs, axis=0)

        self.df_index = 0
        self.few_shot_prompt = self.generate_few_shot_prompt() if self.few_shot else ''

        self.question_list = []
        self.answer_list = []
        self.result = []
        self.score = []

    def get_pic(self, img_name, img_bytes=None):
        if self.img_content_type == 'base64':
            f_ext = img_name.lower().split('.')[-1]
            mimetype = self.img_type.get(f_ext)
            if mimetype is None:
                raise ValueError(f"Unsupported image format {f_ext}, select in {self.img_type.keys()}")
            return f"data:{mimetype};base64,{base64.b64encode(img_bytes).decode('utf-8')}"
        elif self.img_content_type == 'http_url':
            return f"{self.MMMU_img_path}/{img_name}"
        elif self.img_content_type == 'http_local':
            local_save_dir = os.path.join(local_url_dir, img_name)
            if not os.path.exists(local_save_dir):
                img = Image.open(BytesIO(img_bytes))
                if self.auto_downscale:
                    original_w, original_h = img.size
                    if original_w > self.auto_ds_wh_thres[0] and original_h > self.auto_ds_wh_thres[1]:
                        img = img.resize((original_w//2, original_h//2), Image.LANCZOS)
                        logger.info(f"Auto downscale image {img_name} from ({original_w}, {original_h}) to ({original_w//2}, {original_h//2})")
                img.save(local_save_dir)
            return f"http://{local_url_ip}:{local_url_port}/{img_name}"
        else:
            raise NotImplementedError(f"Unsupported img_content type {self.img_content_type}")

    def format_example(self, line, include_answer=True):
        if self.debug_img is not None and line[f'image_1']['path'] != self.debug_img:
            return None
        
        self.q_type = line['question_type']
        if self.q_type == 0 and line['question_type'] != "multiple-choice":
            return None
        elif self.q_type == 1 and line['question_type'] != "open":
            return None
        elif self.q_type == 2 and line['question_type'] not in ("multiple-choice", "open"):
            return None
        
        example = "Question: " + line["question"]
        if self.q_type == "multiple-choice":
            opts = eval(line['options'])
            for i, opt in enumerate(opts):
                example += f'\n{self.choices[i]}. {opt}'
        self.question_list.append(line["question"])

        if include_answer:
            example += "\nAnswer: " + line["answer"] + "\n\n"
        else:
            example += "\nAnswer:"
            logger.info(f"Sending {self.SUBJECTS[self.sub_index]} {[line[f'image_{i}']['path'] for i in range(1,8) if line[f'image_{i}'] is not None]}, the answer is {line['answer']}")

        img_content = ''
        for i in range(1,8):
            i_key = f"image_{i}"
            if line[i_key] is not None:
                img_content += f'![]({self.get_pic(line[i_key]["path"], line[i_key]["bytes"])})\n'

        return img_content + example

    def generate_few_shot_prompt(self):
        def format_subject(subject):
            l = subject.split("_")
            s = ""
            for entry in l:
                s += " " + entry
            return s.strip()

        prompt = "The following are multiple choice questions (with answers) about {}.\n\n".format(
            format_subject(self.SUBJECTS[self.sub_index])
        )

        k = min(self.num_few_shot, self.dev_df.shape[0])
        if k == -1:
            k = self.dev_df.shape[0]
        for i in range(k):
            qa = self.format_example(self.dev_df.iloc[i, :], include_answer=True)
            if qa is None:
                continue
            prompt += qa
        return prompt

    def getBatch(self, batch_size=1, n_repeat=1):
        assert batch_size==1
        self.updateDF()
        if self.dev_df is None and self.val_df is None:
            return None, 0

        full_prompt_list = []
        
        for row in self.val_df.iloc[self.df_index:self.df_index+batch_size].to_dict(orient='records'):
            question = self.format_example(row, include_answer=False)
            if question is None:
                continue
            full_prompt = self.few_shot_prompt + question if self.few_shot else question
            full_prompt_list.append(full_prompt)
            if 'answer' in row:
                self.answer_list.append(row['answer'])        
        self.df_index += batch_size

        if not full_prompt_list:
            return self.getBatch(batch_size)
        else:
            return full_prompt_list[0] if n_repeat==1 else [full_prompt_list[0],]*n_repeat, 1 if self.q_type=="multiple-choice" else 10
        
    def inputPredict(self, pred):
        logger.info(f"Get {self.model_name}'s prediction: {pred}, the answer is {self.answer_list[-1]}")
        self.result.append(pred)
        if self.answer_list != []:
            if self.q_type == "multiple-choice":
                correct = 1 if pred == self.answer_list[-1] else 0
            else:
                correct = 1 if self.answer_list[-1] in pred else 0
            self.score.append(correct)

    def cal_mmmu(self):
        acc_sum_dict = dict()
        acc_norm_sum_dict = dict()
        cnt_dict = dict()
        acc_sum = 0.0
        cnt = 0

        for class_ in self.SUBJECTS:
            if class_ not in self.res:
                continue
            acc_sum_dict[class_] = sum(self.res[class_])
            acc_norm_sum_dict[class_] = 0.0
            cnt_dict[class_] = len(self.res[class_])

            acc_sum += sum(self.res[class_])
            cnt += len(self.res[class_])
        print("\n", "total cnt:", cnt, "\n")
        for k in self.SUBJECTS:
            if k in cnt_dict:
                if cnt_dict[k]>0:
                    print("%s ACC: %.2f " % (k, acc_sum_dict[k] / cnt_dict[k] * 100))
        acc = acc_sum / cnt * 100 if cnt>0 else -1
        print("AVERAGE ACC:%.2f " % (acc))
        return acc

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test HF checkpoint.")
    """Provide extra arguments required for tasks."""
    group = parser.add_argument_group(title="Evaluation options")
    group.add_argument("-n", "--name", type=str, default="tgi", help="Model name, None to debug")
    group.add_argument("-d", "--eval_data_path", type=str, help="Path to eval data")
    group.add_argument("-s", "--save_score_path", type=str, help="Path to save score results")
    group.add_argument("-t", "--img_content_type", type=str, default="http_local",help="base64, http_url, http_local")
    group.add_argument("--QA_type", type=int, default=3, help="0:single-choice(sc), 1:open, 2:sc+open, 3:all")
    group.add_argument("--MMMU_img_path", type=str, help="MMMU_img_path")
    group.add_argument("--few_shot", action="store_true", default=False, help="Use QA to help model")
    group.add_argument("--num_few_shot", type=int, default=5, help="Num of QA to help model")
    group.add_argument("--debug", action="store_true", default=False, help="Print infos.")
    group.add_argument("--debug_img", type=str, help="Only process this one img")
    group.add_argument("--auto_downscale", action="store_true", default=False, help="Avoid high res images.")
    group.add_argument("--auto_ds_wh_thres", type=int, nargs=2, default=[1000,1000], help="Auto downscale width and height threshold")
    group.add_argument("--save_results", action="store_true", default=False, help="Save results.")

    group.add_argument("--ip", "-i", type=str, default="0.0.0.0")
    group.add_argument("--port", "-p", type=str, default="8080")

    group.add_argument("--local_ip", type=str, default="0.0.0.0")
    group.add_argument("--local_port", type=int, default=5000)
    group.add_argument("--local_path", type=str, default="/tmp/MMMU_images")

    args = parser.parse_args()
    local_url_dir = args.local_path
    local_url_ip = args.local_ip
    local_url_port = args.local_port


    answers_list = []
    question_list = []

    if args.img_content_type == 'http_local':
        from http.server import SimpleHTTPRequestHandler, HTTPServer
        from threading import Thread
        class CustomHTTPHandler(SimpleHTTPRequestHandler):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, directory=local_url_dir, **kwargs)

        if not os.path.exists(local_url_dir):
            os.mkdir(local_url_dir)

        # 启动图片服务器
        server = HTTPServer((local_url_ip, local_url_port), CustomHTTPHandler)
        Thread(target=server.serve_forever, daemon=True).start()

    time_start = time.time()
    m = MMMU_dataset(args.name, args.eval_data_path, args.few_shot, args.num_few_shot, args.save_score_path, args.QA_type, args.img_content_type, args.MMMU_img_path, args.debug, args.debug_img, args.auto_downscale, args.auto_ds_wh_thres)
    if not args.name or args.name == 'None':
        while True:
            prompt, n_dec_token = m.getBatch()
            if prompt is None:
                break
            m.inputPredict("A")
    else:
        from openai import OpenAI
        client = OpenAI(base_url=f"http://{args.ip}:{args.port}/v1", api_key="-")
        while True:
            prompt, n_dec_token = m.getBatch()
            if args.debug:
                print(n_dec_token, prompt)
            if n_dec_token == 0:
                break
            question_list.extend(prompt) #存储题目

            while True:
                try:
                    c = client.completions.create(
                        model="tgi",
                        prompt=prompt,
                        max_tokens=n_dec_token,
                        echo=True,
                    )
                    break
                except:
                    print("pausing")
                    time.sleep(1)
                    continue
            
            pred = c.choices[0].text.strip()
            answers_list.extend(pred) #存储回答
            m.inputPredict(pred)
        pass
    acc = m.cal_mmmu()
    time_end = time.time()
    print(f"time cost: {time_end - time_start:.3f} s")

    # if args.save_results:
    path = os.path.join(os.getcwd(), "results")
    if not os.path.exists(path):
        os.mkdir(path)

    logger.info(f"Saving results to results/output.csv...")
    results = {
        "model_path": "/data/Qwen2.5-VL-7B-Instruct",
        "dataset_path": args.eval_data_path,
        "dataset_type": "MMMU",
        "batch_size": 1,
        "tp_size": 1,
        "backend": "TGI",
        "shot_num": args.num_few_shot if args.few_shot else 0,
        "max_tokens": 15000,
        "max_seq_len": 1,
        "accuracy": str(acc)+"%"
    }

    #保存提问和对应回答为csv文件
    with open("results/output.csv", mode="w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["Question", "Answer"])
        for ans, q in zip(answers_list, question_list):
            writer.writerow([q, ans])

    # 使用 json.dumps 生成格式化后的 JSON 字符串
    json_data = json.dumps(results, indent=4, ensure_ascii=False)
    current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # 将 JSON 字符串写入文件
    output_file = os.path.join(path, f"{current_time}.json")
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(json_data)
        
    print(f"结果已写出到{output_file}")

### 先运行None保存本地图片，然后再通过服务运行
### python evaluate_mmmu.py -d /home/share/models/MMMU --auto_downscale -n None
### python evaluate_mmmu.py -d /home/share/models/MMMU --auto_downscale -i 0.0.0.0 -p 8080 --save_score_path results
### 若声明了--save_score_path results，则会保存每个科目的结果到results文件夹下，支持断点继续；从头开始则删除整个results文件夹
