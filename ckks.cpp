#include <iostream>
#include <vector>
#include "seal/seal.h"
#include <iomanip>
#include <math.h>
#include <cmath>
#include <fstream>
#include <string>
#include <cstdint>
#include <algorithm>
#include <chrono>

using namespace seal;
using namespace std;
using namespace std::chrono;

#define path "epoch_161+0.9829+CSUMX2_unit.bin"
#define storage "sumdata_new.csv"

size_t poly_modulus_degree = 8192;
double scale= pow(2.0,30); 



//生成密钥对


uint32_t trans(ifstream& file) {
    uint32_t value;
    file.read(reinterpret_cast<char*>(&value), sizeof(value));
    reverse(reinterpret_cast<char*>(&value), reinterpret_cast<char*>(&value) + sizeof(value));
    return value;
}

vector<vector<double>> read_images(const string& images_path, int length, int batch) {

    ifstream file(images_path, ios::binary);

    uint32_t magic_number = trans(file);
    uint32_t num_images = trans(file);
    uint32_t channel = 1;
    uint32_t num_rows = trans(file);
    uint32_t num_cols = trans(file);

    //cout<<magic_number<<" "<<num_images<<" "<<channel<<" "<<num_rows<<" "<<num_cols<<endl;

    size_t image_size = channel * num_rows * num_cols;
    //cout<<image_size<<endl;

    vector<uint8_t> data(image_size);
    vector<vector<double>> images(image_size, vector<double>(batch));
    int i, j;

    streampos tt = file.tellg();
    streampos s_pos = tt + (streampos)(length * image_size);
    file.seekg(s_pos, ios::beg);

    for (j = 0; j < batch && file.peek() != EOF; j++)
    {
        file.read(reinterpret_cast<char*>(data.data()), image_size);

        for (i = 0; i < image_size; i++)
        {
            //cout<<(int)data[i]<<"\t";
            images[i][j] = ((double)data[i]) / 255;
            //cout<<images[i]<<"\t";
        }
    }
    cout << images[0][0] << endl;
    return images;
}

vector<vector<double>> load() {
    vector<vector<double>> param;
    ifstream file(path, std::ios::binary);
    while (file.peek() != EOF)
    {
        int32_t ndims;
        file.read(reinterpret_cast<char*>(&ndims), 4);
        std::vector<int32_t> dims(ndims);
        for (auto& dim : dims)
        {
            file.read(reinterpret_cast<char*>(&dim), 4);
        }
        
        size_t elements = 1;
        for (auto dim : dims) elements *= dim;

        vector<double> para(elements);
        file.read(reinterpret_cast<char*>(para.data()), elements * sizeof(double));

        param.push_back(para);
    }
    for (auto p : param)
    {
        cout << p.size() << " " << fixed << setprecision(10) << p[0] << endl;
    }
    return param;
}

int read_label(const string& label_path, int num)
{
    ifstream file(label_path, ios::binary);
    uint32_t magic_number = trans(file);
    uint32_t num_labels = trans(file);

    uint8_t label;
    streampos tt = file.tellg() + (streampos)num;
    file.seekg(tt, ios::beg);
    file.read(reinterpret_cast<char*>(&label), 1);

    return (int)label;
}


void Unit(vector<Ciphertext>& batch, int& channel, vector<double>& weight, vector<double>& bias, int& row, int& col, int target_chan, SEALContext context)
{
    auto unit_start = high_resolution_clock::now();
    Evaluator evaluator(context);
    CKKSEncoder encoder(context);

    int a = (int)sqrt((int)batch.size() * target_chan / (channel * (int)bias.size()));
    int target_row = row / a, target_col = col / a;
    vector<Ciphertext> result(bias.size());
    int chan, tar, i, j, m, n;
    for (tar = 0; tar < target_chan; tar++)
    {
        for (i = 0; i < target_row; i++)
        {
            for (j = 0; j < target_col; j++)
            {
                bool flag = false;
                Ciphertext sum;
                for (chan = 0; chan < channel; chan++)
                {
                    for (m = 0; m < row; m++)
                    {
                        for (n = 0; n < col; n++)
                        {
                            if (weight[(((((tar * target_row + i) * target_col + j) * channel + chan) * row + m) * col + n)] > 0.0001 || weight[(((((tar * target_row + i) * target_col + j) * channel + chan) * row + m) * col + n)] < -0.0001)
                            {
                                Ciphertext mu;
                                Plaintext plain_p;
                                encoder.encode(weight[(((((tar * target_row + i) * target_col + j) * channel + chan) * row + m) * col + n)], batch[i].scale(), plain_p);
                                evaluator.mod_switch_to_inplace(plain_p, batch[i].parms_id());
                                evaluator.multiply_plain(batch[(((chan)*row + m) * col + n)], plain_p, mu);
                                if (flag == false)
                                {
                                    sum=mu;
                                    flag = true;
                                }
                                else
                                {
                                    evaluator.add_inplace(sum, mu);
                                }
                            }
                        }
                    }
                }
                Plaintext plain_p;
                encoder.encode(bias[((tar * target_row + i) * target_col + j)], sum.scale(), plain_p);
                evaluator.add_plain(sum, plain_p, result[((tar * target_row + i) * target_col + j)]);
            }
        }
    }
    channel = target_chan;
    row = target_row;
    col = target_col;

    batch.resize(channel * row * col);
    for (i = 0; i < channel * row * col; i++)
    {
        evaluator.rescale_to_next(result[i],batch[i]);
        batch[i].scale() = scale;
    }

    auto unit_end = high_resolution_clock::now();
    auto duration = duration_cast<microseconds>(unit_end - unit_start);
    cout << "unit:" << duration.count() / 1e6 << "秒" << endl;
}


void Softplus(vector<Ciphertext>& batch, int channel, int row, int col, PublicKey public_key, RelinKeys& relin_keys, SEALContext context)//batch[i] 60 210
{
    auto softplus_start = high_resolution_clock::now();
    Encryptor encryptor(context, public_key);
    Evaluator evaluator(context);
    CKKSEncoder encoder(context);

    int i;
    Ciphertext one;
    double log2 = log(2);
    Plaintext p_125;

    for (i = 0; i < channel * row * col; i++)
    {
        Plaintext plain_p;
        encoder.encode(0.5, scale, plain_p);
        evaluator.mod_switch_to_inplace(plain_p, batch[i].parms_id());
        evaluator.multiply_plain(batch[i], plain_p, one);
        //evaluator.rescale_to_next_inplace(one);
        //one.scale() = scale;
        //encryptor.encrypt(plain_p, one);
        //evaluator.multiply_inplace(one,batch[i]);//0.5x
        //evaluator.relinearize_inplace(one, relin_keys);

        evaluator.square_inplace(batch[i]);
        evaluator.relinearize_inplace(batch[i], relin_keys);
        evaluator.rescale_to_next_inplace(batch[i]);
        batch[i].scale() = scale;

        encoder.encode(0.125, scale, plain_p);
        evaluator.mod_switch_to_inplace(plain_p, batch[i].parms_id());
        evaluator.multiply_plain_inplace(batch[i], plain_p);//0.125x^2
        evaluator.mod_switch_to_inplace(one, batch[i].parms_id());

        evaluator.add_inplace(batch[i], one);
        encoder.encode(log2, batch[i].scale(), plain_p);
        evaluator.mod_switch_to_inplace(plain_p, batch[i].parms_id());
        evaluator.add_plain_inplace(batch[i], plain_p);
        evaluator.rescale_to_next_inplace(batch[i]); 
        batch[i].scale() = scale;
    }
    //cout << "softplus" << batch[0]<< endl;
    auto softplus_end = high_resolution_clock::now();
    auto duration = duration_cast<microseconds>(softplus_end - softplus_start);
    cout << "softplus:" << duration.count() / 1e6 << "秒" << endl;
}

vector<Ciphertext> Linear(vector<Ciphertext>& batch, vector<double>& weight, vector<double>& bias, int length, int target, SEALContext context)
{
    auto linear_start = high_resolution_clock::now();
    Evaluator evaluator(context);
    CKKSEncoder encoder(context);

    //cout << "weight" << weight[0][0] << endl;
    //cout << "bias" << bias[0] << endl;
    //cout << "flatten" << batch[0][0][0] << " " << batch[0][0][10] << endl;

    vector<Ciphertext> result(target);

    int i, j;
    for (i = 0; i < target; i++)
    {
        //vector<double>weight = read_weight(weight_pos, bias_pos, i);
        //cout << "weight"<<weight[0] << endl;
        Ciphertext sum;
        Plaintext b;
        for (j = 0; j < length; j++)
        {
            Ciphertext temp;
            Plaintext w;
            encoder.encode(weight[i * length + j],batch[i].scale(), w);
            evaluator.mod_switch_to_inplace(w, batch[i].parms_id());
            evaluator.multiply_plain(batch[j], w, temp);//180 210
            if (j == 0)
            {
                sum=temp;
            }
            else
            {
                evaluator.add_inplace(sum, temp);
                //cout << sum << "\t";
            }
        }
        //double bias = read_bias(bias_pos, i);
        //cout << "bias"<<bias << endl;
        encoder.encode(bias[i], sum.scale(), b);
        evaluator.mod_switch_to_inplace(b, sum.parms_id());
        evaluator.add_plain(sum,b, result[i]);
    }
    //cout << result.size() << " " << result[0].size() << " " << result[0][0].size() << endl;
    //weight_pos = bias_pos;
    //cout << "linear" <<  result[0]<<endl;
    batch.resize(target);
    for (i = 0; i < target; i++)
    {
        evaluator.rescale_to_next(result[i],batch[i]);
    }
    auto linear_end = high_resolution_clock::now();
    auto duration = duration_cast<microseconds>(linear_end - linear_start);
    cout << "linear:" << duration.count() / 1e6 << "秒" << endl;
    return result;
}

vector<Ciphertext> evaluation(vector<Ciphertext>& batch, string seq, int chan, int row, int col, int target, vector<vector<double>>& param, vector<int> target_chan, PublicKey public_key, RelinKeys& relin_keys, SEALContext context)
{
    vector<Ciphertext> result;
    //batch.clear();
    //streampos weight_pos = 0;
    //streampos bias_pos = 0;
    int channel = chan;
    int layer = 0, u_count = 0;
    for (auto i : seq)
    {
        if (i == 'U')
        {
            Unit(batch, channel, param[layer], param[layer + 1], row, col, target_chan[u_count], context);
            u_count++;
            layer += 2;
        }
        else if (i == 'S')
        {
            Softplus(batch, channel, row, col, public_key, relin_keys, context);
        }
        else if (i == 'L')
        {
            Linear(batch, param[layer], param[layer + 1], channel * row * col, target, context);
            layer += 2;
        }
    }
    return result;
}

int main() {
    // 设置加密参数
    EncryptionParameters parms(scheme_type::ckks);
    //size_t poly_modulus_degree = 16384;
    parms.set_poly_modulus_degree(poly_modulus_degree);
    parms.set_coeff_modulus(CoeffModulus::Create(poly_modulus_degree,{ 40, 30, 30, 30, 30, 40 }));

    SEALContext context(parms);

    KeyGenerator keygen(context);
    auto secret_key = keygen.secret_key();
    PublicKey public_key;
    keygen.create_public_key(public_key);
    RelinKeys relin_keys;
    keygen.create_relin_keys(relin_keys);
    GaloisKeys gal_keys;
    keygen.create_galois_keys(gal_keys);
    Encryptor encryptor(context, public_key);
    Evaluator evaluator(context);
    Decryptor decryptor(context, secret_key);

    CKKSEncoder encoder(context);
    cout << scale<<endl;

    long channel = 1, row = 28, col = 28, target = 10, length = 1024;

    int num, i, j, index, accuracy = 0, batch_size = 1024;
    long size = channel * row * col;
    vector<int> target_chan = { 4 };

    vector<vector<double>>param = load();
    //cout << param[0][0] << endl;


    //int mn = 256;////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
    //vector<double> mn_t(mn);
    //for (int mvsc = 0; mvsc < mn; mvsc++)
    //{
    //    mn_t[mvsc] = (double)mvsc / (mn - 1);
    //}

    //Plaintext plain_t;
    //Ciphertext code_t;
    //vector<double> de_t;
    //encoder.encode(mn_t, scale, plain_t);
    //encryptor.encrypt(plain_t, code_t);

    //decryptor.decrypt(code_t, plain_t);
    //encoder.decode(plain_t, de_t);

    //ofstream file("mvsc_16384_256.csv", std::ios_base::app);///////////////////////////////////////////////////////////////////////////////////////////////////
    //for (int mvsc = 0; mvsc < mn; mvsc++)
    //{
    //    file << fixed << setprecision(10) << mn_t[mvsc] << "," << de_t[mvsc] << endl;
    //}
    //file.close();


    for (num = 0; num < length; num +=batch_size)//length(int)numbers.size(); num++)
    {
        //cout << test_images[num][0] << endl;
        auto start = high_resolution_clock::now();
        vector<Ciphertext> batch(size);
        vector<vector<double>> images;
        images = read_images("MNIST\\raw\\t10k-images-idx3-ubyte", num, batch_size);//numbers[num],batch_size);
        cout << "read" << endl;
        cout << size << endl;
        for (i = 0; i < size; i++)
        {
            Plaintext plain_text;

            encoder.encode(images[i], scale, plain_text);
            encryptor.encrypt(plain_text, batch[i]);
        }
        auto end = high_resolution_clock::now();
        auto duration = duration_cast<microseconds>(end - start);
        cout << "enc" << duration.count() / 1e6 << " 秒" << endl;
       

        evaluation(batch, "USL", channel, row, col, target, param, target_chan, public_key, relin_keys,context);

        start = high_resolution_clock::now();
        vector<vector<double>> dec_double(batch_size, vector<double>(target));
        for (i = 0; i < target; i++)
        {
            Plaintext plain_p;
            vector<double> temp_dec;
            decryptor.decrypt(batch[i], plain_p);
            encoder.decode(plain_p,temp_dec);
            for (j = 0; j < batch_size; j++)
            {
                dec_double[j][i] = temp_dec[j];
            }
        }
        end = high_resolution_clock::now();
        duration = duration_cast<microseconds>(end - start);
        cout << "dec" << duration.count() / 1e6 << " 秒" << endl;
        for (j = 0; j < batch_size; j++)
        {
            index = 0;
            double max = dec_double[j][0];
            //cout << num + j << " ";// numbers[num] << " ";
            for (i = 0; i < target; i++)
            {
                if (dec_double[j][i] > max)
                {
                    max = dec_double[j][i];
                    index = i;
                }
                //cout << fixed << setprecision(10) << dec_double[j][i] << " ";
            }
        //}//
            int truelabel = read_label("MNIST/raw/t10k-labels-idx1-ubyte", num + j);// numbers[num]);
            if (index == truelabel)
            {
                accuracy++;
            }
            ofstream file(storage, std::ios_base::app);
            file << num + j << ",";//numbers[num] << ",";
            for (i = 0; i < target - 1; i++)
            {
                file << fixed << setprecision(10) << dec_double[j][i] << ",";
            }
            file << fixed << setprecision(10) << dec_double[j][target - 1] << ",";
            file << index << "," << truelabel << endl;
            file.close();
        }
        ////auto end = high_resolution_clock::now();
        ////auto duration = duration_cast<microseconds>(end - start);
        ////cout << duration.count() / 1e6 << " 秒" << endl;
    }
    return 0;
}