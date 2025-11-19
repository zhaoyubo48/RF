import pandas as pd
import numpy as np
from tqdm import trange
import warnings
from sklearn.ensemble import RandomForestRegressor as RF
from sklearn.model_selection import KFold, train_test_split, GridSearchCV,RandomizedSearchCV
from osgeo import gdal
from sklearn.metrics import r2_score
import argparse

import os
import numpy.ma as ma
from sklearn.preprocessing import StandardScaler

def predictRaster(datasetList, regr,array_input_s,outfilename, mode):
    dataset = datasetList[0].GetDataset()  #gdal.Open（fileName1,0/1）,0只读模式打开影像,0可以省略,1可写模式打开影像，可读可写.
    # band = ds.GetRasterBand(1)
    # nodata = band.GetNoDataValue() #
    geotr = dataset.GetGeoTransform() 
    prj = dataset.GetProjection()
    oX = geotr[0]
    oY = geotr[3]
    cellsize_x = geotr[1]
    cellsize_y = abs(geotr[5])
    ncols = dataset.RasterXSize
    nrows = dataset.RasterYSize
    numOfRS = len(datasetList)
    xBSize = ncols
    yBSize = nrows

    if mode == 'R':
        outds = gdal.GetDriverByName('GTiff').Create(outfilename, ncols, nrows, 1, gdal.GDT_Float32,
                                                     ['compress=LZW', 'tiled=yes'])
    elif mode == 'C':
        outds = gdal.GetDriverByName('GTiff').Create(outfilename, ncols, nrows, 1, gdal.GDT_Byte)
    else:
        outds = gdal.GetDriverByName('GTiff').Create(outfilename, ncols, nrows, 1, gdal.GDT_Byte)
    outband = outds.GetRasterBand(1)
    outds.SetGeoTransform(geotr)
    outds.SetProjection(prj)

    for j in range(0, nrows, yBSize):
        if j + yBSize < nrows:
            numRows = yBSize
        else:
            numRows = nrows - j

        for i in range(0, ncols, xBSize):
            if i + xBSize < ncols:
                numCols = xBSize
            else:
                numCols = ncols - i

            x = int(i * cellsize_x + oX)
            y = int(oY - j * cellsize_y)
            sampleList = []

            for band in datasetList:
                sampleData = band.ReadAsArray(i, j, numCols, numRows)

                sampleList.append(sampleData.reshape(1, numCols * numRows)[0])


            predictedBlock = regr.predict(array_input_s)
            result = predictedBlock.reshape(numRows, numCols)
            outband.WriteArray(result, i, j)

def create_tif(out_path, dataset, band_num):
    # 创建输出图像
    driver = gdal.GetDriverByName('GTiff')

    output_ds = driver.Create(out_path, dataset.RasterXSize, dataset.RasterYSize, band_num, gdal.GDT_Float32)
    geotr = dataset.GetGeoTransform() #获取地理坐标
    prj = dataset.GetProjection()
    output_ds.SetGeoTransform(geotr)
    output_ds.SetProjection(prj)

    return output_ds
def readimage(in_band):#定义读取影像
    # in_band = in_ds.GetRasterBand(1)
    band = in_band.ReadAsArray()
    xsize = in_band.XSize
    ysize = in_band.YSize
    nodata = in_band.GetNoDataValue()

    band[np.isnan(band)] =0
    array_mask = ma.masked_equal(band, 0)
    array =array_mask.reshape(xsize * ysize, 1)
    return array

file_name_arr =['2000-2']
param_arr = ['']
y_arr = [ 11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30]
def get_args():
    parser = argparse.ArgumentParser(description='Water Quality Retrievals models',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--img_dir', type=str, default=r"D:\202410taihu",
                        help='Input rs img dir')
    parser.add_argument('--fanyan_result', type=str,
                        default=r"D:\202410taihu",
                        help='fanyan result save dir')
    return parser.parse_args()

args = get_args()
for file_index, file_name in enumerate(file_name_arr):
    print('\n\n------------反演', file_name, '参数------------\n\n')
    txt_dir = os.path.join(args.img_dir, file_name, 'r2.txt')


#读训练样本.xlsl，制作训练样本
    data=pd.read_excel(os.path.join(args.img_dir, file_name, '样本.xlsx'))
    df = np.array(data.values)
    x = df[:, 5:11]#landsat7的6个波段，若换成landsat8或哨兵-2或其他影像，则根据波段信息修改
    r = (x[:, 3 - 1]).reshape(-1, 1)
    g = (x[:, 2 - 1]).reshape(-1, 1)
    b = (x[:, 1 - 1]).reshape(-1, 1)
    nir = (x[:, 4 - 1]).reshape(-1, 1)
    b5 = (x[:, 5 - 1]).reshape(-1, 1)
    b7 = (x[:, 6 - 1]).reshape(-1, 1)
    # (nir - r) / (nir + r)
    ndvi = ((x[:, 4 - 1] - x[:, 3 - 1]) / (x[:, 4 - 1] + x[:, 3 - 1])).reshape(-1, 1)
    # (g - nir) / (g + nir)
    ndwi = ((x[:, 2 - 1] - x[:, 4 - 1]) / (x[:, 2 - 1] + x[:, 4 - 1])).reshape(-1, 1)
    # nir / r
    rvi = ((x[:, 4 - 1]) / (x[:, 4 - 1])).reshape(-1, 1)
    # nir - r
    dvi = ((x[:, 4 - 1] - x[:, 3 - 1])).reshape(-1, 1)
    x = np.concatenate((b,g, r,  nir, b5,b7, ndvi, ndwi, rvi,dvi), axis=1)

    #读遥感影像
    dataset = gdal.Open(os.path.join(args.img_dir, file_name, ''))
    bs = []
    bs_array = []
    for i in range(1, dataset.RasterCount + 1):      
        bs.append(dataset.GetRasterBand(i))
    b=bs[1 - 1].ReadAsArray().reshape(-1,1)
    g = bs[2 - 1].ReadAsArray().reshape(-1,1)
    r = bs[3 - 1].ReadAsArray().reshape(-1,1)
    nir = bs[4 - 1].ReadAsArray().reshape(-1,1)
    b5 = bs[5 - 1].ReadAsArray().reshape(-1,1)
    b7 = bs[6 - 1].ReadAsArray().reshape(-1,1)
    ndvi = ((nir - r) / (nir + r)).reshape(-1,1)
    ndwi = ((g - nir) / (nir + g)).reshape(-1,1)
    rvi=(nir/r).reshape(-1,1)
    dvi = (nir - r).reshape(-1,1)
    bs_array=np.hstack((b,g, r,  nir, b5,b7, ndvi, ndwi, rvi,dvi))
    np.nan_to_num(bs_array, copy=False)

    # 逐参数反演
    for index, y_index in  enumerate(y_arr):
        y = df[:,y_index:y_index+1]
        #RF model
        X_train, X_test, y_train, y_test = train_test_split(x, y, train_size=0.6, random_state=4)
        model = RF()
        RF_params = {'random_state': 100,
                     'bootstrap': [True],
                     'max_depth': 2,
                     'max_features': 5,
                     'min_samples_leaf': 1,
                     'min_samples_split': 1,
                     'n_estimators': 50}
        optimized_RF = RandomizedSearchCV(model, RF_params, cv=4, scoring='neg_mean_squared_error', n_iter=10,
                                          verbose=1, n_jobs=-1, random_state=5)
        y_train = y_train.squeeze()
        RFmodel = model.fit(X_train, y_train)
        print('预测', param_arr[index], '参数')

        #计算R2,并写入到逐月文件夹中
        train_pred = RFmodel.predict(X_train)
        test_pred = RFmodel.predict(X_test).reshape(y_test.shape[0], y_test.shape[1])
        r2=r2_score(y_test, test_pred)
        print(param_arr[index] + '参数预测精度:R2=', r2)  # 查看预测精度
        with open(txt_dir, 'a') as f:
            f.write(param_arr[index] + '的r方为 : ' + str(r2) + '\n')

        # Construct the result directory path correctly
        result_dir = os.path.join(args.fanyan_result, file_name, "反演结果")

        # Ensure the full path to the directory is created
        if not os.path.exists(result_dir):
            os.makedirs(result_dir)  # This will create all necessary intermediate directories

        # Continue with the rest of the code
        predictRaster(bs, RFmodel, bs_array, os.path.join(result_dir, f"{file_name}-out-{param_arr[index]}.tif"), 'R')
    dataset = None
    tmp_ds = None


