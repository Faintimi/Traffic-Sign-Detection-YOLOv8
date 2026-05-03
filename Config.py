#coding:utf-8

# 图片及视频检测结果保存路径
save_path = 'save_data'
class_list = ['Green Light', 'Red Light', 'Speed Limit 10', 'Speed Limit 100', 'Speed Limit 110', 'Speed Limit 120', 'Speed Limit 20', 'Speed Limit 30', 'Speed Limit 40', 'Speed Limit 50', 'Speed Limit 60', 'Speed Limit 70', 'Speed Limit 80', 'Speed Limit 90', 'Stop']  # Replace with your list of classes
# 使用的模型路径
model_path = r'runs/detect/train-5/weights/best.pt'
names = {0: 'Green Light', 1: 'Red Light', 2: 'Speed Limit 10', 3: 'Speed Limit 100',4:'Speed Limit 110',5:'Speed Limit 120',6:'Speed Limit 20',7:'Speed Limit 30',8:'Speed Limit 40',9:'Speed Limit 50',10:'Speed Limit 60',11:'Speed Limit 70',12:'Speed Limit 80',13:'Speed Limit 90',14:'Stop'}
# # class names
# names:  [ 'hand-raising', 'reading', 'writing','using phone', 'bowing the head', 'leaning over the table']
CH_names = ['绿灯',
    '红灯',
    '限速10',
    '限速100',
    '限速110',
    '限速120',
    '限速20',
    '限速30',
    '限速40',
    '限速50',
    '限速60',
    '限速70',
    '限速80',
    '限速90',
    '停止标识']