//------------------------------------------------------------------------------
// <copyright file="MainWindow.xaml.cs" company="Microsoft">
//     Copyright (c) Microsoft Corporation.  All rights reserved.
// </copyright>
//------------------------------------------------------------------------------
namespace Microsoft.Samples.Kinect.ColorBasics
{
    using Microsoft.Kinect;
    using Microsoft.Win32;
    using SharpAvi.Codecs;
    using SharpAvi.Output;
    using System;
    using System.ComponentModel;
    using System.Diagnostics;
    using System.Globalization;
    using System.IO;
    using System.Linq;
    using System.Windows;
    using System.Windows.Controls;
    using System.Windows.Media;
    using System.Windows.Media.Imaging;

    /// <summary>
    /// Interaction logic for MainWindow.xaml
    /// </summary>
    public partial class MainWindow : Window
    {
        /// <summary>
        /// Active Kinect sensor
        /// </summary>
        private KinectSensor sensor;

        public Boolean isRecording;

        /// <summary>
        /// Path of the .avi file selected via the Select Path button
        /// </summary>
        private string recordingFilePath;

        /// <summary>
        /// Writer for the .avi file currently being recorded, non-null only while recording
        /// </summary>
        private AviWriter aviWriter;

        /// <summary>
        /// Video stream of the .avi file currently being recorded
        /// </summary>
        private IAviVideoStream aviVideoStream;

        /// <summary>
        /// Writer for the _depth.avi file currently being recorded, non-null only while recording
        /// </summary>
        private AviWriter depthAviWriter;

        /// <summary>
        /// Video stream of the _depth.avi file currently being recorded
        /// </summary>
        private IAviVideoStream aviVideoStreamDepth;

        /// <summary>
        /// Bitmap that will hold color information
        /// </summary>
        private WriteableBitmap colorBitmap;

        /// <summary>
        /// Intermediate storage for the color data received from the camera
        /// </summary>
        private byte[] colorPixels;

        /// <summary>
        /// Grayscale Bgr32 buffer that the 16-bit infrared colorPixels are converted into for display and recording
        /// </summary>
        private byte[] infraredColorPixels;

        /// <summary>
        /// Intermediate storage for the raw depth data received from the camera
        /// </summary>
        private short[] depthPixels;

        /// <summary>
        /// Grayscale Bgr32 buffer that depthPixels is converted into before being written to the depth video
        /// </summary>
        private byte[] depthColorPixels;

        /// <summary>
        /// Skeletons from the most recently delivered skeleton frame
        /// </summary>
        private Skeleton[] latestSkeletons;

        /// <summary>
        /// Index of the next frame to be written to the recording, reset when recording starts
        /// </summary>
        private int recordedFrameIndex;

        /// <summary>
        /// Writer for the .csv file that accompanies the current recording, non-null only while recording
        /// </summary>
        private StreamWriter jointsCsvWriter;

        /// <summary>
        /// Fixed order in which joints are written to the .csv file, must match between header and rows
        /// </summary>
        private static readonly JointType[] JointTypesInCsvOrder = (JointType[])Enum.GetValues(typeof(JointType));

        /// <summary>
        /// The single running instance of this window, used by RecordingHub to reach it from a remote SignalR call.
        /// </summary>
        public static MainWindow Instance { get; private set; }

        /// <summary>
        /// Initializes a new instance of the MainWindow class.
        /// </summary>
        public MainWindow()
        {
            InitializeComponent();
            Instance = this;
        }

        /// <summary>
        /// Execute startup tasks
        /// </summary>
        /// <param name="sender">object sending the event</param>
        /// <param name="e">event arguments</param>
        private void WindowLoaded(object sender, RoutedEventArgs e)
        {
            // Look through all sensors and start the first connected one.
            // This requires that a Kinect is connected at the time of app startup.
            // To make your app robust against plug/unplug, 
            // it is recommended to use KinectSensorChooser provided in Microsoft.Kinect.Toolkit (See components in Toolkit Browser).
            foreach (var potentialSensor in KinectSensor.KinectSensors)
            {
                if (potentialSensor.Status == KinectStatus.Connected)
                {
                    this.sensor = potentialSensor;
                    break;
                }
            }

            if (null != this.sensor)
            {
                // Turn on the color stream to receive color frames
                this.sensor.ColorStream.Enable(ColorImageFormat.InfraredResolution640x480Fps30);

                this.sensor.DepthStream.Enable();      // skeleton tracking is derived from depth, so this must be on too
                this.sensor.SkeletonStream.Enable();   // starts continuous tracking
                this.sensor.SkeletonFrameReady += this.SensorSkeletonFrameReady;

                // Allocate space to put the pixels we'll receive
                this.colorPixels = new byte[this.sensor.ColorStream.FramePixelDataLength];
                this.infraredColorPixels = new byte[this.sensor.ColorStream.FrameWidth * this.sensor.ColorStream.FrameHeight * sizeof(int)];

                // Allocate space for the raw depth data and the grayscale buffer it gets converted into
                this.depthPixels = new short[this.sensor.DepthStream.FramePixelDataLength];
                this.depthColorPixels = new byte[this.sensor.DepthStream.FramePixelDataLength * sizeof(int)];

                // This is the bitmap we'll display on-screen
                this.colorBitmap = new WriteableBitmap(this.sensor.ColorStream.FrameWidth, this.sensor.ColorStream.FrameHeight, 96.0, 96.0, PixelFormats.Bgr32, null);

                // Set the image we display to point to the bitmap where we'll put the image data
                this.Image.Source = this.colorBitmap;

                // Add an event handler to be called whenever there is new color frame data
                this.sensor.ColorFrameReady += this.SensorColorFrameReady;

                this.sensor.DepthFrameReady += this.SensorDepthFrameReady;

                // Start the sensor!
                try
                {

                    this.sensor.Start();
                }
                catch (IOException)
                {
                    this.sensor = null;
                }
            }
            Microsoft.Owin.Hosting.WebApp.Start<Startup>("http://+:8081/");

        }

        /// <summary>
        /// Execute shutdown tasks
        /// </summary>
        /// <param name="sender">object sending the event</param>
        /// <param name="e">event arguments</param>
        private void WindowClosing(object sender, System.ComponentModel.CancelEventArgs e)
        {
            if (null != this.aviWriter)
            {
                this.aviWriter.Close();
                this.aviWriter = null;
                this.aviVideoStream = null;
            }

            if (null != this.depthAviWriter)
            {
                this.depthAviWriter.Close();
                this.depthAviWriter = null;
                this.aviVideoStreamDepth = null;
            }

            if (null != this.jointsCsvWriter)
            {
                this.jointsCsvWriter.Close();
                this.jointsCsvWriter = null;
            }

            if (null != this.sensor)
            {
                this.sensor.Stop();
            }
        }


        private void SensorSkeletonFrameReady(object sender, SkeletonFrameReadyEventArgs e)
        {
            using (SkeletonFrame skeletonFrame = e.OpenSkeletonFrame())
            {
                if (skeletonFrame == null) return;
                this.latestSkeletons = new Skeleton[skeletonFrame.SkeletonArrayLength];
                skeletonFrame.CopySkeletonDataTo(this.latestSkeletons);

                bool skeletonVisible = this.latestSkeletons.Any(s => s.TrackingState == SkeletonTrackingState.Tracked);
                this.SkeletonDetectedLabel.Visibility = skeletonVisible ? Visibility.Visible : Visibility.Collapsed;
            }
        }

        /// <summary>
        /// Event handler for Kinect sensor's ColorFrameReady event
        /// </summary>
        /// <param name="sender">object sending the event</param>
        /// <param name="e">event arguments</param>
        private void SensorColorFrameReady(object sender, ColorImageFrameReadyEventArgs e)
        {
            using (ColorImageFrame colorFrame = e.OpenColorImageFrame())
            {
                if (colorFrame != null)
                {
                    // Copy the pixel data from the image to a temporary array
                    colorFrame.CopyPixelDataTo(this.colorPixels);

                    // Infrared frames are 16 bits per pixel (little-endian); keep the high byte
                    // of each pixel and expand it into a grayscale Bgr32 pixel
                    for (int i = 0, colorIndex = 0; i < this.colorPixels.Length; i += 2, colorIndex += 4)
                    {
                        byte intensity = this.colorPixels[i + 1];

                        this.infraredColorPixels[colorIndex] = intensity;     // B
                        this.infraredColorPixels[colorIndex + 1] = intensity; // G
                        this.infraredColorPixels[colorIndex + 2] = intensity; // R
                    }

                    // Write the pixel data into our bitmap
                    this.colorBitmap.WritePixels(
                    new Int32Rect(0, 0, this.colorBitmap.PixelWidth, this.colorBitmap.PixelHeight),
                    this.infraredColorPixels,
                    this.colorBitmap.PixelWidth * sizeof(int),
                    0);

                    if (this.isRecording && this.aviVideoStream != null)
                    {
                        this.aviVideoStream.WriteFrame(true, this.infraredColorPixels, 0, this.infraredColorPixels.Length);

                        Skeleton trackedSkeleton = null;
                        if (this.latestSkeletons != null)
                        {
                            trackedSkeleton = this.latestSkeletons.FirstOrDefault(s => s.TrackingState == SkeletonTrackingState.Tracked);
                        }

                        this.WriteJointsCsvRow(this.recordedFrameIndex, trackedSkeleton);

                        this.recordedFrameIndex++;
                    }
                }
            }
        }

        /// <summary>
        /// Event handler for Kinect sensor's DepthFrameReady event
        /// </summary>
        /// <param name="sender">object sending the event</param>
        /// <param name="e">event arguments</param>
        private void SensorDepthFrameReady(object sender, DepthImageFrameReadyEventArgs e)
        {
            using (DepthImageFrame depthFrame = e.OpenDepthImageFrame())
            {
                if (depthFrame == null)
                {
                    return;
                }

                // Copy the raw depth data from the image to a temporary array
                depthFrame.CopyPixelDataTo(this.depthPixels);

                int minDepth = depthFrame.MinDepth;
                int maxDepth = depthFrame.MaxDepth;

                // Convert each 16-bit depth+player-index value into a grayscale Bgr32 pixel,
                // nearer = brighter, unknown depth (0) = black
                for (int i = 0, colorIndex = 0; i < this.depthPixels.Length; i++, colorIndex += 4)
                {
                    int depth = this.depthPixels[i] >> DepthImageFrame.PlayerIndexBitmaskWidth;
                    byte intensity = depth == 0 ? (byte)0 : (byte)(255 - (255 * (depth - minDepth) / (maxDepth - minDepth)));

                    this.depthColorPixels[colorIndex] = intensity;     // B
                    this.depthColorPixels[colorIndex + 1] = intensity; // G
                    this.depthColorPixels[colorIndex + 2] = intensity; // R
                }

                if (this.isRecording && this.aviVideoStreamDepth != null)
                {
                    this.aviVideoStreamDepth.WriteFrame(true, this.depthColorPixels, 0, this.depthColorPixels.Length);
                }
            }
        }

        /// <summary>
        /// Starts recording in response to a StartRecording call from RecordingHub. That call
        /// arrives on a SignalR thread-pool thread, so the actual work is marshaled onto the UI thread.
        /// </summary>
        public void BeginRecordingFromRemote()
        {
            this.Dispatcher.Invoke(new Action(() => this.Button_Start_Recording(this, null)));
        }

        /// <summary>
        /// Stops recording in response to a StopRecording call from RecordingHub. That call
        /// arrives on a SignalR thread-pool thread, so the actual work is marshaled onto the UI thread.
        /// </summary>
        public void EndRecordingFromRemote()
        {
            this.Dispatcher.Invoke(new Action(() => this.Button_Stop_Recording(this, null)));
        }

        private void Button_Start_Recording(object sender, RoutedEventArgs e)
        {
            if (this.isRecording || null == this.sensor)
            {
                return;
            }

            if (string.IsNullOrEmpty(this.recordingFilePath))
            {
                MessageBox.Show("Select a path before starting the recording.", "Color Basics");
                return;
            }

            this.aviWriter = new AviWriter(this.recordingFilePath)
            {
                FramesPerSecond = 30
            };

            this.aviVideoStream = this.aviWriter.AddUncompressedVideoStream(
                this.sensor.ColorStream.FrameWidth,
                this.sensor.ColorStream.FrameHeight);

            string depthFilePath = Path.Combine(
                Path.GetDirectoryName(this.recordingFilePath),
                Path.GetFileNameWithoutExtension(this.recordingFilePath) + "_depth.avi");

            this.depthAviWriter = new AviWriter(depthFilePath)
            {
                FramesPerSecond = 30
            };

            this.aviVideoStreamDepth = this.depthAviWriter.AddUncompressedVideoStream(
                this.sensor.DepthStream.FrameWidth,
                this.sensor.DepthStream.FrameHeight);

            string jointsFilePath = Path.ChangeExtension(this.recordingFilePath, ".csv");
            this.jointsCsvWriter = new StreamWriter(jointsFilePath, false);
            this.WriteJointsCsvHeader();

            this.recordedFrameIndex = 0;
            this.isRecording = true;
            this.RecordingIndicator.Visibility = Visibility.Visible;
        }

        private void Button_Stop_Recording(object sender, RoutedEventArgs e)
        {
            this.isRecording = false;
            this.RecordingIndicator.Visibility = Visibility.Collapsed;

            if (null != this.aviWriter)
            {
                this.aviWriter.Close();
                this.aviWriter = null;
                this.aviVideoStream = null;
            }

            if (null != this.depthAviWriter)
            {
                this.depthAviWriter.Close();
                this.depthAviWriter = null;
                this.aviVideoStreamDepth = null;
            }

            if (null != this.jointsCsvWriter)
            {
                this.jointsCsvWriter.Close();
                this.jointsCsvWriter = null;
            }
        }

        /// <summary>
        /// Writes the column header row to the joints .csv file: frame index, whether a skeleton
        /// was tracked, then X/Y/Z for each joint in <see cref="JointTypesInCsvOrder"/> order.
        /// </summary>
        private void WriteJointsCsvHeader()
        {
            string[] header = new string[2 + (JointTypesInCsvOrder.Length * 3)];
            int i = 0;
            header[i++] = "FrameIndex";
            header[i++] = "SkeletonTracked";

            foreach (JointType jointType in JointTypesInCsvOrder)
            {
                header[i++] = jointType.ToString() + "_X";
                header[i++] = jointType.ToString() + "_Y";
                header[i++] = jointType.ToString() + "_Z";
            }

            this.jointsCsvWriter.WriteLine(string.Join(",", header));
        }

        /// <summary>
        /// Writes one data row to the joints .csv file for the given recorded frame.
        /// <paramref name="trackedSkeleton"/> may be null when nobody was tracked for this frame,
        /// in which case every joint column is left blank.
        /// </summary>
        private void WriteJointsCsvRow(int frameIndex, Skeleton trackedSkeleton)
        {
            string[] fields = new string[2 + (JointTypesInCsvOrder.Length * 3)];
            int i = 0;
            fields[i++] = frameIndex.ToString(CultureInfo.InvariantCulture);
            fields[i++] = trackedSkeleton != null ? "1" : "0";

            foreach (JointType jointType in JointTypesInCsvOrder)
            {
                if (trackedSkeleton != null)
                {
                    SkeletonPoint position = trackedSkeleton.Joints[jointType].Position;
                    fields[i++] = position.X.ToString(CultureInfo.InvariantCulture);
                    fields[i++] = position.Y.ToString(CultureInfo.InvariantCulture);
                    fields[i++] = position.Z.ToString(CultureInfo.InvariantCulture);
                }
                else
                {
                    fields[i++] = string.Empty;
                    fields[i++] = string.Empty;
                    fields[i++] = string.Empty;
                }
            }

            this.jointsCsvWriter.WriteLine(string.Join(",", fields));
        }

        private void Button_Select_Path(object sender, RoutedEventArgs e)
        {
            var dialog = new SaveFileDialog
            {
                Filter = "AVI video (*.avi)|*.avi",
                FileName = "KinectRecording.avi"
            };

            if (dialog.ShowDialog(this) == true)
            {
                this.recordingFilePath = dialog.FileName;
            }
        }

    }
}