from utils import data_dir, generate_frames, match_dirs, video_files


def main():
    for split in ('train', 'test'):
        total = 0
        for match in match_dirs(data_dir, split):
            count = 0
            for video in video_files(match):
                frames = generate_frames(video)
                print(f'[{split} / {match.name} / {video.name}]\tvideo frames: {frames}')
                count += frames
            print(f'[{split} / {match.name}]\ttotal frames: {count}')
            total += count
        print(f'[{split}]:\ttotal frames: {total}')


if __name__ == '__main__':
    main()
