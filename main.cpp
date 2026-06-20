#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <ctime>

using namespace std;

// Class untuk enkapsulasi fungsi aktivasi
class Activation {
public:
    static double sigmoid(double x) {
        return 1.0 / (1.0 + exp(-x));
    }

    static double sigmoid_derivative(double x) {
        // x di sini diasumsikan sudah merupakan nilai hasil dari fungsi sigmoid
        return x * (1.0 - x);
    }
};

// Class Neural Network
class NeuralNetwork {
private:
    int input_size;
    int hidden_size;
    int output_size;
    double learning_rate;

    // Matriks Bobot dan Bias
    vector<vector<double>> w_hidden; // Ukuran: [hidden_size][input_size]
    vector<double> b_hidden;         // Ukuran: [hidden_size]
    
    vector<vector<double>> w_output; // Ukuran: [output_size][hidden_size]
    vector<double> b_output;         // Ukuran: [output_size]

    // Fungsi helper untuk menghasilkan angka acak antara -1.0 sampai 1.0
    double getRandom() {
        return ((double)rand() / RAND_MAX) * 2.0 - 1.0;
    }

public:
    // Constructor untuk inisialisasi arsitektur NN secara dinamis
    NeuralNetwork(int inputs, int hidden, int outputs, double lr) {
        input_size = inputs;
        hidden_size = hidden;
        output_size = outputs;
        learning_rate = lr;

        // Alokasi memori dan inisialisasi bobot hidden layer
        w_hidden.resize(hidden_size, vector<double>(input_size));
        b_hidden.resize(hidden_size);
        for (int i = 0; i < hidden_size; i++) {
            b_hidden[i] = getRandom();
            for (int j = 0; j < input_size; j++) {
                w_hidden[i][j] = getRandom();
            }
        }

        // Alokasi memori dan inisialisasi bobot output layer
        w_output.resize(output_size, vector<double>(hidden_size));
        b_output.resize(output_size);
        for (int i = 0; i < output_size; i++) {
            b_output[i] = getRandom();
            for (int j = 0; j < hidden_size; j++) {
                w_output[i][j] = getRandom();
            }
        }
    }

    // Fungsi Prediksi Tunggal / Forward Propagation
    vector<double> predict(const vector<double>& input, vector<double>& hidden_output) {
        // 1. Hitung Hidden Layer
        hidden_output.resize(hidden_size);
        for (int i = 0; i < hidden_size; i++) {
            double activation = b_hidden[i];
            for (int j = 0; j < input_size; j++) {
                activation += input[j] * w_hidden[i][j];
            }
            hidden_output[i] = Activation::sigmoid(activation);
        }

        // 2. Hitung Output Layer
        vector<double> final_output(output_size);
        for (int i = 0; i < output_size; i++) {
            double activation = b_output[i];
            for (int j = 0; j < hidden_size; j++) {
                activation += hidden_output[j] * w_output[i][j];
            }
            final_output[i] = Activation::sigmoid(activation);
        }

        return final_output;
    }

    // Fungsi Pelatihan Model
    void train(const vector<vector<double>>& all_inputs, const vector<vector<double>>& all_targets, int epochs) {
        cout << "Memulai pelatihan Neural Network (OOP)..." << endl;

        for (int epoch = 0; epoch < epochs; epoch++) {
            double total_error = 0;

            for (size_t p = 0; p < all_inputs.size(); p++) {
                vector<double> hidden_output;
                
                // ---- 1. FORWARD PROPAGATION ----
                vector<double> final_output = predict(all_inputs[p], hidden_output);

                // ---- 2. BACKPROPAGATION ----
                // Hitung Delta Output Layer
                vector<double> delta_output(output_size);
                for (int i = 0; i < output_size; i++) {
                    double error = all_targets[p][i] - final_output[i];
                    total_error += error * error;
                    delta_output[i] = error * Activation::sigmoid_derivative(final_output[i]);
                }

                // Hitung Delta Hidden Layer
                vector<double> delta_hidden(hidden_size);
                for (int i = 0; i < hidden_size; i++) {
                    double error = 0.0;
                    for (int j = 0; j < output_size; j++) {
                        error += delta_output[j] * w_output[j][i];
                    }
                    delta_hidden[i] = error * Activation::sigmoid_derivative(hidden_output[i]);
                }

                // ---- 3. UPDATE WEIGHTS & BIASES ----
                // Update Output Layer
                for (int i = 0; i < output_size; i++) {
                    for (int j = 0; j < hidden_size; j++) {
                        w_output[i][j] += learning_rate * delta_output[i] * hidden_output[j];
                    }
                    b_output[i] += learning_rate * delta_output[i];
                }

                // Update Hidden Layer
                for (int i = 0; i < hidden_size; i++) {
                    for (int j = 0; j < input_size; j++) {
                        w_hidden[i][j] += learning_rate * delta_hidden[i] * all_inputs[p][j];
                    }
                    b_hidden[i] += learning_rate * delta_hidden[i];
                }
            }

            if (epoch % 10 == 0) {
                cout << "Epoch " << epoch << " - Error: " << total_error << endl;
            }
        }
    }
};

int main() {
    // Pengondisian seed acak
    srand(time(0));

    // Dataset XOR (Diubah ke format matriks 2D untuk target agar dinamis)
    vector<vector<double>> inputs = {
        {0.0, 0.0}, {0.0, 1.0}, {1.0, 0.0}, {1.0, 1.0}
    };
    vector<vector<double>> targets = {
        {0.0}, {1.0}, {1.0}, {0.0}
    };

    // Membuat objek NN: 2 Input, 2 Hidden Neuron, 1 Output, Learning Rate = 0.1
    NeuralNetwork nn(2, 1000, 1, 0.1);

    // Proses Training
    nn.train(inputs, targets, 50000);

    // Proses Testing / Pengujian
    cout << "\n--- Hasil Pengujian Setelah Pelatihan (OOP) ---" << endl;
    for (size_t p = 0; p < inputs.size(); p++) {
        vector<double> dummy_hidden; // Penampung internal untuk fungsi predict
        vector<double> output = nn.predict(inputs[p], dummy_hidden);

        cout << "Input: " << inputs[p][0] << ", " << inputs[p][1] 
             << " -> Prediksi: " << (output[0] > 0.5 ? 1 : 0) 
             << " (Nilai Asli: " << output[0] << ")" << endl;
    }

    return 0;
}