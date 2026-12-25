# Wearable fall detection

Graduation project, Birzeit University, 2026. Team of three.

A small wearable that notices when someone falls, asks them if they're okay, and alerts a caregiver if they aren't. It's meant for elderly people who live alone, so missing a real fall is the worst mistake it can make.

The code is in a private team repository. I'm happy to walk through it: [ruaadiab2002@gmail.com](mailto:ruaadiab2002@gmail.com).

## How it works

```mermaid
flowchart LR
  A[MPU6500 sensor<br/>3 s of motion at 50 Hz] --> B{Peak above 2.5 g?}
  B -->|no| A
  B -->|yes, over Wi-Fi| C[FastAPI server<br/>filter and normalize]
  C --> D[CNN-BiLSTM<br/>fall or daily activity?]
  D -->|daily activity| A
  D -->|fall| E[Device asks:<br/>are you okay?]
  E -->|I'm fine| A
  E -->|fallen, or no answer| F[Email and Telegram message<br/>to the caregiver]
```

The check happens in two stages. The ESP32 does the cheap one: most windows never reach 2.5 g, so they're dropped on the device and nothing is sent. Only the suspicious ones go to the server, where the neural network looks at the full three seconds. That saves traffic, and the model only has to separate falls from things that look like falls, such as sitting down hard.

The voice question is there because a false alarm costs something too. If a caregiver gets woken up for nothing a few times, they stop trusting the device.

## The model

| | |
|---|---|
| Input | 6 channels (3-axis accelerometer and gyroscope), 150 samples per window |
| Windows | 3 seconds, 75% overlap |
| Cleaning | 4th-order low-pass filter at 5 Hz |
| Network | convolutional layers for the shape of the movement, then a bidirectional LSTM for its order in time |
| Training | focal loss, because falls are rare in the data, and mixup |
| Dataset | SisFall, resampled from 200 Hz to 50 Hz, plus recordings we made with our own device |

SisFall was recorded with two accelerometers. We only kept the channels our sensor really has, so the model never learned from data the device can't give it.

## Results

Tested on people the model never saw during training, one young adult and one elderly person from SisFall:

| Accuracy | Sensitivity | Specificity |
|---|---|---|
| 97.21% | 98.78% | 97.12% |

Sensitivity is the share of real falls it catches, and it's the number we cared about most.

Two people is a small test group. The next step would be testing with more people wearing the real device, especially elderly people.

## What I did

I built the data pipeline and the model, trained it, reworked the backend, and co-wrote and tested the ESP32 firmware. My two teammates worked on the hardware, the firmware and the first version of the backend.

`Python` `TensorFlow/Keras` `NumPy` `SciPy` `FastAPI` `SQLite` `C++` `PlatformIO` `ESP32` `MPU6500`

[Back to my profile](https://github.com/ruaa-diab)
