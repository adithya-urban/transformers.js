import { Sam3TrackerModel, Tensor } from "../../../src/transformers.js";

export default () => {
  describe("Sam3TrackerModel boxes-only prompts", () => {
    it.each([1, 2])("returns one mask group per box for %i box(es)", async (numBoxes) => {
      const decoder = {
        inputNames: ["input_boxes", "input_labels", "input_points", "image_embeddings.0"],
        async run({ input_boxes, input_labels, input_points }) {
          // The exported decoder requires one empty point group, regardless of the number of boxes.
          expect(input_points.dims).toEqual([1, 1, 0, 2]);
          expect(input_labels.dims).toEqual([1, 1, 0]);
          const boxes = input_boxes.dims[1];
          return { pred_masks: new Tensor("float32", new Float32Array(boxes * 3), [1, boxes, 3, 1, 1]).ort_tensor };
        },
      };
      const model = new Sam3TrackerModel({ model_type: "sam3_tracker", vision_config: { num_feature_levels: 1 } }, { prompt_encoder_mask_decoder: decoder }, {});
      const { pred_masks } = await model({
        input_boxes: new Tensor("float32", new Float32Array([0, 0, 2, 2, 1, 1, 3, 3].slice(0, numBoxes * 4)), [1, numBoxes, 4]),
        "image_embeddings.0": new Tensor("float32", new Float32Array(1), [1, 1, 1, 1]),
      });

      expect(pred_masks.dims).toEqual([1, numBoxes, 3, 1, 1]);
    });
  });
};
