import json
d = json.load(open('/tmp/roma_blobs.json'))
lines = []
for s in d['siblings']:
    n = s['rfilename']
    if n.startswith('.gitattributes'):
        continue
    url = 'https://hf-mirror.com/h-siyuan/RoMA-27B/resolve/main/' + n
    lines.append(url)
    lines.append('  out=' + n)
open('/dev/shm/tangzh_roma/aria2.txt', 'w').write('\n'.join(lines) + '\n')
print('wrote', len(lines) // 2, 'files')
