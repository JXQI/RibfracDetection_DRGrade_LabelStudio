# """
# OCR:https://ocr.xinhuokj.com/
# """
#
import os
import time
from os.path import join
import pandas as pd
import shutil
import logging
from functools import partial
"""
refrence:https://blog.csdn.net/weixin_39576270/article/details/111526546
"""
from selenium import webdriver
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.common.by import By
from selenium.webdriver.common.alert import Alert
from selenium.webdriver.common.action_chains import ActionChains
from collections import defaultdict
import multiprocessing
import tempfile

data_type={
    "3D Wide" : ['buttonExportScreenShot'],
    "Angio Macula" : [
        # 'buttonExportScreenShot',
        'buttonExportAngiography_0',
        'buttonExportAngiography_1',
        'buttonExportAngiography_2',
        'buttonExportAngiography_3',
        'buttonExportBscanCanvas',
        # 'buttonExportDensityMap', #TODO:找不到标签了，对应哪张图像？
        'buttonExportFunduscolor',
        'buttonExportFundusredfree',

        "M_lastActive", # 切换要下载的数据类型

        # 'buttonExportScreenShot',
        'buttonExportEnface_0',
        'buttonExportEnface_1',
        'buttonExportEnface_2',
        'buttonExportEnface_3'
    ],
    'Angio Disc' : [
            # 'buttonExportScreenShot',
            'buttonExportAngiography_0',
            'buttonExportAngiography_1',
            'buttonExportAngiography_2',
            'buttonExportAngiography_3',
            'buttonExportBscanCanvas',
            # 'buttonExportDensityMap',
            'buttonExportFunduscolor',
            'buttonExportFundusredfree',
            
             "A_lastActive", # 切换要下载的数据类型

            # 'buttonExportScreenShot',
            'buttonExportEnface_0',
            'buttonExportEnface_1',
            'buttonExportEnface_2',
            'buttonExportEnface_3',
            ]
    }
d_list=["3D Wide",'Angio Disc',"Angio Macula"]
lr_list=["OD(R)","OS(L)"]

class GetData:
    """
    path:需要保存的目录
    """
    def __init__(self, path, url, userID, passwd, patient_list):
        self.download_path = path
        print(self.download_path)
        # # 默认下载路径
        self.dpath = os.getcwd()
        # self.download_path = join(dpath, 'tmp')
        # if os.path.exists(self.download_path):
        #     shutil.rmtree(self.download_path)
        # else:
        #     os.makedirs(self.download_path)

        self.eyes = ["OS", "OD"]
        self.url = url
        self.userID = userID
        self.passwd = passwd
        self.patient_list = [patient_list]
        self.success_nums = []
        self.failed_nums = []
        # 用户登陆
        self.login()

    """
    获得病人姓名和病号（xls文件默认name_id.xls）
    OCR生成excel文件，需要添加列名name,id,核对姓名和id无误
    """
    def get_name_id(self):
        xls_path=join(self.path,"name_id.xls")
        df=pd.read_csv(xls_path)
        self.names=df['name'].tolist()
        self.ids=df['id'].tolist()
        assert len(self.names)==len(self.ids)
    """
    爬取数据。创建文件夹-输入病人id-选取数据-改变下载路径-爬取数据
    """
    def download_data(self, index=0):
        # self.OS_OD_Path=[os.makedirs(join(self.path,self.names[index],eye)) for eye in self.eyes]
        # TODO:爬取数据

        return_value = "correct"

        for patient_ID in self.patient_list:
            try:
                self.get_singleyes_(patient_ID)
            except:
                print("error id is : {}".format(patient_ID))
                return_value = patient_ID
        self.driver.close()

        return return_value
    """
    用户登陆
    """
    def login(self):
        # 设置下载路径
        options=webdriver.ChromeOptions()
        prefs = {'profile.default_content_settings.popups': 0, 'download.default_directory': self.download_path}
        options.add_experimental_option('prefs', prefs)
        options.add_argument('--headless')
        driver = webdriver.Chrome(options=options)
        # driver.implicitly_wait(30)
        driver.maximize_window()
        driver.get(self.url)
        driver.find_element(By.ID, "userID").clear()
        driver.find_element(By.ID, "userID").send_keys(self.userID)  # 输入搜索内容
        driver.find_element(By.ID, "password").send_keys(self.passwd)

        self.driver=driver

    def get_keys(self, text):
        """
        得到当前疾病的类型和左右眼
        :param text:
        :return:
        """
        os_od,dieas=None,None
        # loc,type，选择要下载的图片
        for d_ in d_list:
            if d_ in text:
                dieas = d_
        for lr_ in lr_list:
            if lr_ in text:
                os_od = lr_
        return (os_od,dieas)

    def get_disease(self,patientID):
        """
        获取病人的检查项目，得到id列表
        :param patientID:
        :return:
        """
        patientID = patientID + "\n\f"
        patientElem = WebDriverWait(self.driver, 30).until(
            EC.presence_of_element_located((By.ID, "patientID"))
        )
        # 输入病人号码
        patientElem.clear()
        patientElem.send_keys(patientID)  # 输入搜索内容
        patientList_1 = WebDriverWait(self.driver, 30).until(
            EC.presence_of_element_located((By.ID, "patientList_1"))
        )
        ActionChains(self.driver).double_click(patientList_1).perform()
        time.sleep(3*WaitTime)
        # self.driver.implicitly_wait(30)
        thumbnailListItem = WebDriverWait(self.driver, 30).until(
            EC.presence_of_all_elements_located((By.CLASS_NAME, "thumbnailListItem"))
        )

        # 获得当前病人疾病类型
        id_list = []
        os_od_alltype_data = defaultdict(list)
        for item in thumbnailListItem:
            id_list.append(item.get_attribute("id"))
            text = item.text.split("\n")
            # OS(L):{3D Wide:id}
            os_or_od, disease_type = self.get_keys(text)
            single_type = {disease_type: item.get_attribute("id")}
            # os_od_alltype_data[text[0]]=single_type
            os_od_alltype_data[os_or_od].append(single_type)
        # OS(L):{3D Wide:id}
        self.os_od_alltype_data = os_od_alltype_data
        self.id_list = id_list

    def move_data(self,patientID):
        """
        移动下载好的图片
        :param patientID:
        :return:
        """
        time.sleep(2)  # 等到所有数据下载完

        patient_path = join(self.dpath, 'data', patientID)
        print("丛 {} 移动到 {} ".format(self.download_path, patient_path))
        if os.path.exists(patient_path):
            for item in os.listdir(patient_path):
                os.remove(join(patient_path, item))
        else:
            os.mkdir(patient_path)
        for img in os.listdir(self.download_path):
            img_path = join(self.download_path, img)
            # print(img_path)
            shutil.move(img_path, patient_path)

    def get_login(self):
        """
        登录到输入病人号的页面
        :return:
        """
        patientElem = WebDriverWait(self.driver, 30).until(
            EC.presence_of_element_located((By.ID, "menuPatient"))
        )
        ActionChains(self.driver).click(patientElem).perform()

    """
    爬取单个眼球的数据
    """
    def get_singleyes_(self, patientID):
        # TODO：改变存储目录，如果不能改变成功直接移动或者创建软链接
        # patientID="196665"
        # 跳转到输入病人的页面
        self.get_login()
        # 得到病人的检查项目
        self.get_disease(patientID)
        # 下载到默认默认目录下 C:\Users\hp\Downloads
        self.download(patientID)



    def export(self):
        """
        弹出下载的列表
        :return:
        """
        elem = WebDriverWait(self.driver, 30).until(
            EC.presence_of_element_located((By.ID, "buttonExport")))
        ActionChains(self.driver).click(elem).perform()
        time.sleep(0.5*WaitTime)
        # self.driver.implicitly_wait(30)

    def download(self,patientID):
        """
        下载图像
        :param patientID:
        :return:
        """
        for os_or_od, disease_list in self.os_od_alltype_data.items():
            for signal_disease in disease_list:
                (disease_name, id), = signal_disease.items()
                try:
                    if disease_name == "3D Wide":
                        continue
                    # id = "EE330495-8A77-47A8-AE13-BB4BE85CB538"
                    os_od_elem = WebDriverWait(self.driver, 30).until(
                        EC.presence_of_element_located((By.ID, id))
                    )
                    # 获取要下载的类型
                    text = os_od_elem.text.split("\n")
                    # 进入当前检查结果
                    ActionChains(self.driver).double_click(os_od_elem).perform()
                    time.sleep(5*WaitTime)  #TODO
                    # self.driver.implicitly_wait(30)
                    # loc,type，选择要下载的图片
                    os_od, diseas=self.get_keys(text)

                    for index, id in enumerate(data_type[diseas]):
                        print(os_od, diseas, index, id)
                        if id=="M_lastActive" or id=="A_lastActive":
                            elem = WebDriverWait(self.driver, 30).until(
                                EC.presence_of_element_located((By.ID, "selectDisplayType")))
                            ActionChains(self.driver).click(elem).perform()
                            time.sleep(0.5*WaitTime)
                            # self.driver.implicitly_wait(30)
                            elem = WebDriverWait(self.driver, 30).until(
                                EC.presence_of_element_located((By.XPATH, "//*[@id=\"selectDisplayTypeBox\"]/ul/li[3]")))
                            ActionChains(self.driver).click(elem).perform()
                        else:
                        # 弹出下载按钮
                            self.export()
                            # 通过id定位
                            elem = WebDriverWait(self.driver, 30).until(
                                EC.presence_of_element_located((By.ID, id)))
                            ActionChains(self.driver).click(elem).perform()
                except:
                    print("download error : {}_{}_{}".format(disease_name, id, patientID))

        # 需要移动到特定的目录下去
        self.move_data(patientID)

    def download_one(self):
        """
        调试脚本
        :return:
        """
        # 选一个疾病
        os_od_elem = WebDriverWait(self.driver, 30).until(
            EC.presence_of_element_located((By.ID, "4F05D2C8-A409-4D36-8809-5556A7A387BB"))
        )
        ActionChains(self.driver).double_click(os_od_elem).perform()
        time.sleep(3*WaitTime)
        elem = WebDriverWait(self.driver, 30).until(
            EC.presence_of_element_located((By.ID, "selectDisplayType")))
        ActionChains(self.driver).click(elem).perform()
        time.sleep(WaitTime)
        # 对第一个元素单独判断，根据class定位
        elem = WebDriverWait(self.driver, 30).until(EC.presence_of_element_located((By.XPATH, "//*[@id=\"selectDisplayTypeBox\"]/ul/li[3]")))
        ActionChains(self.driver).click(elem).perform()

UserID=""
path = "."
# url="http://10.1.1.2/IMAGEnet/"
url = "http://localhost/IMAGEnet/"
userID = "doctor1"
passwd = "imagenet\n\f"
patient_list = []

# 全部需要下载的病人
with open('patients_list.txt') as handle:
    for item in handle.readlines():
        item = item.strip()
        if len(item) == 6:
            patient_list.append(item)
# 已经下载的病人id
for i in os.listdir('./data'):
    if i.isdigit():
       patient_list.remove(i)

# 延时设置
WaitTime = 2


def call(url, userID, passwd, patient_list):
    with tempfile.TemporaryDirectory() as fp_path:
        handle = GetData(path=fp_path, url=url, userID=userID, passwd=passwd, patient_list=patient_list)
        return_value = handle.download_data()

        return return_value

# 下载失败的id, 保存成error.txt
def write(patient_ids):
    with open("error.txt", 'w+') as handle:
        for i in patient_ids:
            handle.write(i+'\n')

if __name__ == "__main__":
    print(patient_list)
    cpu_count = multiprocessing.cpu_count()
    pool = multiprocessing.Pool(6)
    func = partial(call, url, userID, passwd)
    pool.map_async(func, patient_list, callback=write)
    pool.close()
    pool.join()


    # handle = GetData(path=path, url=url, userID=userID, passwd=passwd, patient_list=patient_list)
    # handle.download_data()
    # print("end")
