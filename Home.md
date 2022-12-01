Welcome to the osuTransformer wiki!

## Dataset
During training, osuTransformer takes `.osz` files directly and preprocess them on-the-fly. The `OszDataset` class manages and processes `.osz` files. The directory where the `.osz` files are located is specified in `config.yaml`.

`OszDataset` uses `OszLoader` to load `.osz` files into memory. An `.osz` file comprises multiple `.osu` beatmaps and a single audio file. The loader extracts an audio data and a single `.osu` beatmap per `.osz` file. The beatmap is selected according to a predefined selection criteria (min/max difficulty etc.). Currently, the `OszLoader` assumes that the audio file is named `audio.mp3`, but further improvements can be made by reading the audio filename from the `.osu` metadata. If the loader could not find an audio file and a beatmap file, it will treat the `.osz` file as corrupted and `OszDataset` will skip it.

## Preprocessing
Every audio and beatmap data is preprocessed into audio frames (encoder input) and tokens (decoder input). A segment of frames and its corresponding sequence of tokens constitute a sample.

`OszDataset` uses a parser and a tokenizer to perform the preprocessing step. As an example, suppose that we have a 0.128 second audio sampled at 16kHz (0.128 * 16000 = 2048 samples) and a beatmap with a hit-circle and a slider appearing at 0.05 and 0.1 seconds respectively.

```py
audio_samples : (2048, 1)
osu_beatmap   : ["64,80,50,1,0", "100,100,100,6,1,B|200:200|250:200|250:200|300:150,2,310.123,2|1|2,0:0|0:0|0:2,0:0:0:0:"]
```

First, it will segment the audio samples into frames and parse the beatmap into `Event` objects. Assuming a frame size of 128, there will be 2048 / 128 = 16 audio frames. Frame and event times are in miliseconds.

```py
frames      : (16, 128)
frame_times : [0, 8, 16, ..., 120]
events      : [[p64, p80, circle], [p100, p100, slider_b, cp200, cp200, cp250, cp200, cp260, cp200, cp300, cp150, slides2]]
event_times : [50, 100] 
```

Next, it will tokenize the events and map the tokens to audio frames. Event times are converted into relative time step tokens (In this example, tokens valued 3). Therefore, tokens with indices in the range [`event_start_indices[i]`, `event_end_indices[i]`) belong to the `i`th audio frame. Each time step is 10 miliseconds, audio frames without any hit objects could only have time step tokens. 
```py
event_tokens        : [3, 3, 3, 3, 3, 581, 597, 1030, 3, 3, 3, 3, 3, 617, 617, 1031, 1363, 1363, 1413, 1363, 1423, 1363, 1463, 1313, 1806, 3, 3, 3]
event_start_indices : [0, 0, 1, 2, 3, 4, 4, 5, 9, 10, 11, 11, 12, 13, 26, 27]
event_end_indices   : [0, 1, 2, 3, 4, 4, 5, 9, 10, 11, 11, 12, 13, 26, 27, 28]
```

Then, it will group frames into splits. From each split, it will select a random audio segment, where its starting position is selected from a uniform random distribution. This is a data augmentation technique to increase the diversity of dataset and to prevent overfitting. A visualization of the random selection process:
```
[     split #1     |     split #2     |     split #3     |     split #4     ]
[       [segment]  |   [segment]      | [segment]        |        [segment] ]
```

Assuming that each split has 8 frames and we want to create segments with 4 frames each, we will get 16 / 8 = 2 segments.
```py
segment_frames : [(4, 128), (4, 128)]
segment_tokens : [[3, 3, 581, 597, 1030, 3], [3, 617, 617, 1031, 1363, 1363, 1413, 1363, 1423, 1363, 1463, 1313, 1806, 3, 3, 3]]
```

For each segment, we convert the relative time step tokens into absolute time shift tokens. Each time shift token indicates the amount of time from the beginning of the segment.
```py
segment_frames : [(4, 128), (4, 128)]
segment_tokens : [[6, 581, 597, 1030], [5, 617, 617, 1031, 1363, 1363, 1413, 1363, 1423, 1363, 1463, 1313, 1806]]
```

Finally, both the frame and token sequence in a segment are padded to the required length. The segment is passed to the dataloader as a single sample.

## Datamodule
`OszDataModule` encapsulates the creation of training and validation dataloaders. Dataloaders iterate through `OszDataset` and prepare batches of samples.