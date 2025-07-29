import subprocess
import os
from multiprocessing import Pool
import argparse

args = argparse.ArgumentParser(description="Check sha256sum of model weights")
args.add_argument("--model-id", type=str, default="", help="Model path to check")
args = args.parse_args()

MODEL_SCOPE_URL = 'https://www.modelscope.cn/'
DEST_PTH = '/data/.check_cache/'

'''
Model will only be searched from the following organizations.
If your model is not in following, just remove these and add your own organizations.
'''
ORGANIZATIONS = [
    'deepseek-ai',
    'LLM-Research',
    'Qwen',
]

def search_model(model_id):
    for org in ORGANIZATIONS:
        url = os.path.join(MODEL_SCOPE_URL, org, f'{model_id}.git')
        result = subprocess.run(
            ["git", "ls-remote", url],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10
        )
        if result.returncode == 0:
            return url
    assert False, f"Model {model_id} not found in organizations: {ORGANIZATIONS}"


def clone_repo(repo_url):
    print(f'Cloning from {repo_url} to {DEST_PTH}')
    repo_name = repo_url.split('/')[-1].split('.git')[0]
    if not os.path.exists(DEST_PTH):
        os.mkdir(DEST_PTH)
    if not os.path.exists(os.path.join(DEST_PTH, repo_name)):
        subprocess.run(
            ["git", "clone", repo_url],
            env={"GIT_LFS_SKIP_SMUDGE": "1"},
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=DEST_PTH
        )
    print(f'Cloning done.')

def get_sha256sum(model_name):
    repo_url = search_model(model_name)
    clone_repo(repo_url)
    result = subprocess.run(
        'git lfs ls-files -l | awk \'{print $3, $1}\'',
        env={"GIT_LFS_SKIP_SMUDGE": "1"},
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=f'{DEST_PTH}/{model_name}',
        shell=True,
        text=True,
    )
    assert result.returncode == 0, "Cmd run failed."
    res = {item.split()[0] : item.split()[1] for item in result.stdout.strip().split('\n')}
    return res

def compare_sha256(file_pth, sha256):
    result = subprocess.run(
        ['sha256sum', file_pth],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=f'{DEST_PTH}',
        text=True,
    )
    assert result.returncode == 0, "Cmd run failed."

    cur_256 = result.stdout.strip().split()[0]
    if cur_256 != sha256:
        return f"{file_pth}: WRONG\n cur_sha256:\n{cur_256}\n remote_sha256:\n{sha256}"
    else:
        return f"{file_pth}: RIGHT"

if __name__=="__main__":
    model_name = args.model_id.rstrip('/').split('/')[-1]
    file_shas = get_sha256sum(model_name)
    path_shas = {os.path.join(args.model_id, k): v for k, v in file_shas.items()}

    with Pool(processes=64) as pool:
        results = pool.starmap(compare_sha256, path_shas.items())
    
    for res in results:
        print(res)

    print('Check done..')


