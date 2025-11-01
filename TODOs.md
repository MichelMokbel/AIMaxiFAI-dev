# TODOs

## 1. Eliminate wrong counts:

- [x] Draw a starter count down
- [x] Detect if the full body is present not the side view
- [x] Video size optimization
- ~~[ ] Detect the bar and its movements~~

## 2. Squat Angles:

- [x] Knee
- [x] Hips
- [x] Foot depth (toes do not pass the knees)
- [x] Back curvature
- [x] Limbs length and ratios
- ~~[ ] Elbows angles~~

## 3. Camera setup: side view, first person view and field of view

- [x] Configure the engine on the side view
- [x] Configure the engine on the first view

## 4. Voice feedback

- [x] Fixed message
- [x] Add delay after errors
- ~~[ ] Human voice~~

## 5. Solution setup: local hardware and cloud

- [x] Collect all options in an Excel sheet

## 6. Create endpoints for integration

- [ ] Check backend integration endpoints

## 7. Reconfigure the angles based on the annotations

- [x] Run against Omar's annotation
- [x] Recalculate the correct angles

## 9. Addons

- [x] Measure hip alignment - (Front view)
- [x] Measure knees distance - (Front view)
- [x] Use the middle third of the camera view as a detection zoon
- [x] Stop work out if 2 or more persons are in the detection zoon
- [x] Start after count down of 5 sec
- [x] Update rep completion formula

## 10. Test

- [ ] Clip all available videos to be starting with performance
- [x] Collect all videos in one place
- [ ] Check that all videos have annotations
- [ ] Benchmark on all the annotated videos
- [ ] Test on all videos with zoom out factor
- [ ] Create a unit test for the squat exercies by runing the pipeline on one side video and another front view

## 11. API

- [x] Convert current repo to an API
- [ ] Add websockets to sync analysis visualization to frontend
- [ ] Sync analysis data to UI and DB
